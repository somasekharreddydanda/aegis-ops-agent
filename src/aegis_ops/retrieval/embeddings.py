"""Dense embedding backends, local SQLite vector index, and PostgreSQL pgvector DDL/query adapter."""

from abc import ABC, abstractmethod
from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from aegis_ops.domain.models import DocumentChunk, UserContext


def _tokenize_ngrams(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9_+-]+", text.lower())
    unigrams = words
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return unigrams + bigrams


class BaseEmbedder(ABC):
    """Abstract dense embedding generator."""

    @abstractmethod
    def fit(self, texts: list[str]) -> None:
        """Fit corpus statistics if applicable (no-op for pretrained models)."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode document texts into L2-normalized 2D float32 vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Encode single query into L2-normalized 1D float32 vector."""


class LocalSVDEmbedder(BaseEmbedder):
    """Zero-download deterministic TF-IDF + TruncatedSVD dense embedder (pure NumPy/SciPy)."""

    def __init__(self, dim: int = 256, max_features: int = 12000) -> None:
        self.dim = dim
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.projection: np.ndarray | None = None
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        if not texts:
            self._fitted = False
            return

        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []
        for text in texts:
            toks = _tokenize_ngrams(text)
            tokenized_docs.append(toks)
            doc_freq.update(set(toks))

        most_common = doc_freq.most_common(self.max_features)
        self.vocab = {term: idx for idx, (term, _) in enumerate(most_common)}
        n_docs = len(texts)
        n_terms = len(self.vocab)
        if n_terms < 2 or n_docs < 2:
            self._fitted = False
            return

        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0 for term, _ in most_common],
            dtype=np.float64,
        )
        mat = self._build_tfidf_matrix(tokenized_docs)
        k = max(2, min(self.dim, min(mat.shape) - 1))
        _, _, vt = svds(mat, k=k, random_state=42)
        # Reverse singular vectors so highest-variance components appear first
        self.projection = vt[::-1].T.astype(np.float32)
        self._fitted = True

    def _build_tfidf_matrix(self, tokenized_docs: list[list[str]]) -> sparse.csr_matrix:
        assert self.idf is not None
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for r_idx, toks in enumerate(tokenized_docs):
            counts = Counter(t for t in toks if t in self.vocab)
            if not counts:
                continue
            for term, tf in counts.items():
                c_idx = self.vocab[term]
                sublinear_tf = 1.0 + math.log(tf)
                rows.append(r_idx)
                cols.append(c_idx)
                vals.append(sublinear_tf * float(self.idf[c_idx]))
        mat = sparse.csr_matrix((vals, (rows, cols)), shape=(len(tokenized_docs), len(self.vocab)), dtype=np.float64)
        row_norms = np.sqrt(mat.multiply(mat).sum(axis=1)).A1
        row_norms[row_norms == 0.0] = 1.0
        inv_norms = sparse.diags(1.0 / row_norms)
        return inv_norms @ mat

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not self._fitted or self.projection is None:
            self.fit(texts)
        if not self._fitted or self.projection is None:
            return np.zeros((len(texts), self.dim), dtype=np.float32)
        mat = self._build_tfidf_matrix([_tokenize_ngrams(t) for t in texts])
        dense = mat @ self.projection
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (dense / norms).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted or self.projection is None:
            return np.zeros((self.dim,), dtype=np.float32)
        mat = self._build_tfidf_matrix([_tokenize_ngrams(query)])
        dense = (mat @ self.projection)[0]
        norm = float(np.linalg.norm(dense))
        if norm > 0.0:
            dense = dense / norm
        return dense.astype(np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Adapter for HuggingFace / BGE-M3 dense encoders when sentence-transformers is installed."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> None:
        return None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return np.asarray(vec, dtype=np.float32)


class BedrockEmbedder(BaseEmbedder):
    """Amazon Bedrock Titan/Cohere embedding adapter (requires AWS credentials)."""

    def __init__(self, region: str = "us-east-1", model_id: str = "amazon.titan-embed-text-v2:0") -> None:
        self.region = region
        self.model_id = model_id
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3  # type: ignore[import-not-found]

            self._client = boto3.client("bedrock-runtime", region_name=self.region)
        return self._client

    def fit(self, texts: list[str]) -> None:
        return None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_query(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        client = self._get_client()
        resp = client.invoke_model(
            modelId=self.model_id,
            body=json.dumps({"inputText": query, "normalize": True}),
        )
        payload = json.loads(resp["body"].read())
        return np.asarray(payload["embedding"], dtype=np.float32)


class SQLiteVectorStore:
    """Persistent SQLite dense vector & RBAC chunk store (local mirror of pgvector)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    section_path TEXT NOT NULL,
                    content TEXT NOT NULL,
                    allowed_roles_json TEXT NOT NULL,
                    department TEXT NOT NULL,
                    sensitivity TEXT NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        """Replace/upsert chunk rows with serialized float32 dense vectors."""
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_chunks")
            for chunk, vec in zip(chunks, embeddings, strict=True):
                vec_f32 = np.asarray(vec, dtype=np.float32)
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        chunk_id, doc_id, title, section_path, content,
                        allowed_roles_json, department, sensitivity,
                        token_estimate, metadata_json, embedding_blob, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.title,
                        chunk.section_path,
                        chunk.content,
                        json.dumps(chunk.allowed_roles),
                        chunk.department,
                        chunk.sensitivity,
                        chunk.token_estimate,
                        json.dumps(chunk.metadata),
                        vec_f32.tobytes(),
                        int(vec_f32.shape[0]),
                    ),
                )
            conn.commit()

    def load_all_chunks(self) -> list[DocumentChunk]:
        """Load all indexed chunks from SQLite."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM kb_chunks ORDER BY chunk_id").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def search_dense(
        self,
        query_vector: np.ndarray,
        user: UserContext,
        top_k: int = 12,
    ) -> list[tuple[DocumentChunk, float]]:
        """Cosine-similarity vector search strictly filtered by user RBAC role."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM kb_chunks").fetchall()

        q_vec = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_unit = q_vec / q_norm

        candidates: list[tuple[DocumentChunk, float]] = []
        for row in rows:
            allowed_roles = json.loads(row["allowed_roles_json"])
            if user.role not in allowed_roles and user.role != "ops_admin":
                continue
            vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            if vec.shape[0] != q_unit.shape[0]:
                continue
            score = float(np.dot(q_unit, vec))
            candidates.append((self._row_to_chunk(row), score))

        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[:top_k]

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            title=row["title"],
            section_path=row["section_path"],
            content=row["content"],
            allowed_roles=json.loads(row["allowed_roles_json"]),
            department=row["department"],
            sensitivity=row["sensitivity"],
            token_estimate=int(row["token_estimate"]),
            metadata=json.loads(row["metadata_json"]),
        )


class PgVectorSchema:
    """Reference PostgreSQL + pgvector DDL and RBAC-filtered HNSW cosine query."""

    DDL_TEMPLATE = """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS kb_chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        title TEXT NOT NULL,
        section_path TEXT NOT NULL,
        content TEXT NOT NULL,
        allowed_roles TEXT[] NOT NULL,
        department TEXT NOT NULL,
        sensitivity TEXT NOT NULL,
        embedding vector({dim}) NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_kb_chunks_roles ON kb_chunks USING GIN (allowed_roles);
    CREATE INDEX IF NOT EXISTS idx_kb_chunks_hnsw ON kb_chunks USING hnsw (embedding vector_cosine_ops);
    """

    QUERY_SQL = """
    SELECT chunk_id, doc_id, title, section_path, content, allowed_roles,
           1 - (embedding <=> %(query_vec)s::vector) AS cosine_similarity
    FROM kb_chunks
    WHERE %(user_role)s = ANY(allowed_roles) OR %(user_role)s = 'ops_admin'
    ORDER BY embedding <=> %(query_vec)s::vector
    LIMIT %(top_k)s;
    """


def create_embedder(backend: str, model_name: str, dim: int = 256, aws_region: str = "us-east-1") -> BaseEmbedder:
    """Factory returning configured dense embedding backend."""
    if backend == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    if backend == "bedrock":
        return BedrockEmbedder(region=aws_region)
    return LocalSVDEmbedder(dim=dim)
