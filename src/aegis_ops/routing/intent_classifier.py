"""Intent classification supporting Calibrated TF-IDF Linear and LoRA/PEFT Transformer models."""

from collections import Counter
import json
import math
from pathlib import Path
import re
import time
import numpy as np
from aegis_ops.domain.models import IntentPrediction, TicketIntent


_KEYWORD_PRIORS: dict[TicketIntent, tuple[str, ...]] = {
    TicketIntent.SETTLEMENT_DELAY: ("settlement", "payout", "t+2", "delayed", "pending batch", "disbursement", "utr"),
    TicketIntent.CHARGEBACK_DISPUTE: ("chargeback", "dispute", "representment", "fraud claim", "reason code", "10.4", "4853"),
    TicketIntent.REFUND_ADJUSTMENT: ("refund", "reversal", "partial credit", "customer return", "credit adjustment"),
    TicketIntent.WEBHOOK_FAILURE: ("webhook", "callback", "504", "timeout", "hmac", "signature", "retry queue"),
    TicketIntent.KYC_COMPLIANCE_HOLD: ("kyc", "aml", "ofac", "sanctions", "compliance hold", "beneficial owner", "document verification"),
    TicketIntent.API_AUTH_ERROR: ("401", "403", "unauthorized", "jwt", "oauth", "api key", "token expired", "mtls"),
    TicketIntent.DUPLICATE_DEBIT: ("duplicate", "charged twice", "double debit", "idempotency", "two debits"),
    TicketIntent.ACCOUNT_LIMIT_INCREASE: ("limit increase", "threshold", "daily cap", "volume cap", "velocity limit"),
}


def tokenize_ngrams(text: str) -> list[str]:
    """Extract unigram and bigram lowercase tokens for intent classification."""
    words = re.findall(r"[a-z0-9_+-]+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class CalibratedTfidfLinearModel:
    """Self-contained TF-IDF + L2 Multinomial Logistic Regression with Temperature Scaling."""

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        weights: np.ndarray,
        bias: np.ndarray,
        classes: list[str],
        temperature: float = 1.0,
    ) -> None:
        self.vocab = vocab
        self.idf = idf
        self.weights = weights
        self.bias = bias
        self.classes = classes
        self.temperature = temperature

    def vectorize(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(t for t in tokenize_ngrams(text) if t in self.vocab)
            if not counts:
                continue
            for term, tf in counts.items():
                col = self.vocab[term]
                mat[row_idx, col] = (1.0 + math.log(tf)) * float(self.idf[col])
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        return mat

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        x = self.vectorize(texts)
        logits = (x @ self.weights.T + self.bias) / max(1e-3, self.temperature)
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[str]:
        probs = self.predict_proba(texts)
        idxs = np.argmax(probs, axis=1)
        return [self.classes[int(i)] for i in idxs]

    def save(self, path: Path) -> None:
        np.savez(
            path,
            vocab_json=np.array(json.dumps(self.vocab)),
            classes_json=np.array(json.dumps(self.classes)),
            idf=self.idf,
            weights=self.weights,
            bias=self.bias,
            temperature=np.array([self.temperature], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> "CalibratedTfidfLinearModel":
        data = np.load(path, allow_pickle=False)
        vocab = json.loads(str(data["vocab_json"].item()))
        classes = json.loads(str(data["classes_json"].item()))
        return cls(
            vocab=vocab,
            idf=data["idf"],
            weights=data["weights"],
            bias=data["bias"],
            classes=classes,
            temperature=float(data["temperature"][0]),
        )


class IntentRouterClassifier:
    """Loads a trained intent router (LoRA/PEFT or Calibrated TF-IDF) with deterministic fallback."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir
        self._linear_model: CalibratedTfidfLinearModel | None = None
        self._lora_model = None
        self._lora_vocab: dict[str, int] | None = None
        self._lora_id2label: dict[int, str] | None = None
        self._loaded_backend = "keyword_fallback"
        if model_dir is not None:
            self.try_load(model_dir)

    def try_load(self, model_dir: Path) -> str:
        """Load best available trained router artifact from disk."""
        linear_path = model_dir / "tfidf_calibrated.npz"
        lora_dir = model_dir / "lora_peft"
        if linear_path.exists():
            self._linear_model = CalibratedTfidfLinearModel.load(linear_path)
            self._loaded_backend = "tfidf_calibrated_lr"
        if (lora_dir / "adapter_config.json").exists() and (lora_dir / "vocab.json").exists():
            try:
                self._load_lora_classifier(lora_dir)
                self._loaded_backend = "lora_peft_transformer"
            except Exception:
                pass
        return self._loaded_backend

    def _load_lora_classifier(self, lora_dir: Path) -> None:
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForSequenceClassification, DistilBertConfig, DistilBertForSequenceClassification

        vocab_payload = json.loads((lora_dir / "vocab.json").read_text(encoding="utf-8"))
        self._lora_vocab = vocab_payload["token_to_id"]
        self._lora_id2label = {int(k): v for k, v in vocab_payload["id_to_label"].items()}

        config_meta = json.loads((lora_dir / "router_meta.json").read_text(encoding="utf-8"))
        base_arch = config_meta.get("base_arch", "local_distilbert")
        base_dir = lora_dir / "base_model"
        if base_arch == "local_distilbert" and base_dir.exists():
            base_model = DistilBertForSequenceClassification.from_pretrained(str(base_dir))
        elif base_arch == "local_distilbert":
            distil_cfg = DistilBertConfig(**config_meta["model_config"])
            base_model = DistilBertForSequenceClassification(distil_cfg)
        else:
            peft_cfg = PeftConfig.from_pretrained(str(lora_dir))
            base_model = AutoModelForSequenceClassification.from_pretrained(
                peft_cfg.base_model_name_or_path,
                num_labels=len(self._lora_id2label),
            )
        model = PeftModel.from_pretrained(base_model, str(lora_dir))
        model.eval()
        self._lora_model = model
        self._torch = torch

    def predict(self, text: str, prefer_backend: str = "auto") -> IntentPrediction:
        """Classify ticket text and return calibrated probabilities and model latency."""
        t0 = time.perf_counter()

        if prefer_backend in ("auto", "lora") and self._lora_model is not None and self._lora_vocab is not None and self._lora_id2label is not None:
            probs = self._predict_lora(text)
            model_name = "lora_peft_transformer"
        elif self._linear_model is not None:
            raw_probs = self._linear_model.predict_proba([text])[0]
            probs = {cls: float(p) for cls, p in zip(self._linear_model.classes, raw_probs, strict=True)}
            model_name = "tfidf_calibrated_lr"
        else:
            probs = self._predict_keyword_prior(text)
            model_name = "keyword_prior_fallback"

        best_label = max(probs, key=lambda k: probs[k])
        confidence = float(probs[best_label])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return IntentPrediction(
            intent=TicketIntent(best_label),
            confidence=round(confidence, 4),
            probabilities={k: round(v, 4) for k, v in sorted(probs.items(), key=lambda x: -x[1])},
            model_name=model_name,
            route_tier="pending",
            latency_ms=latency_ms,
        )

    def _predict_lora(self, text: str, max_len: int = 96) -> dict[str, float]:
        assert self._lora_vocab is not None
        assert self._lora_id2label is not None
        assert self._lora_model is not None

        tokens = text.lower().split()
        unk_id = self._lora_vocab.get("[UNK]", 1)
        cls_id = self._lora_vocab.get("[CLS]", 2)
        pad_id = self._lora_vocab.get("[PAD]", 0)

        ids = [cls_id] + [self._lora_vocab.get(tok.strip(".,!?:;()[]{}\"'"), unk_id) for tok in tokens[: max_len - 1]]
        attn = [1] * len(ids)
        while len(ids) < max_len:
            ids.append(pad_id)
            attn.append(0)

        input_ids = self._torch.tensor([ids], dtype=self._torch.long)
        attention_mask = self._torch.tensor([attn], dtype=self._torch.long)
        with self._torch.no_grad():
            logits = self._lora_model(input_ids=input_ids, attention_mask=attention_mask).logits[0]
            probs_t = self._torch.softmax(logits, dim=-1).cpu().numpy()

        return {self._lora_id2label[idx]: float(probs_t[idx]) for idx in range(len(probs_t))}

    @staticmethod
    def _predict_keyword_prior(text: str) -> dict[str, float]:
        lower = text.lower()
        scores: dict[str, float] = {}
        for intent, keywords in _KEYWORD_PRIORS.items():
            hits = sum(1 for kw in keywords if kw in lower)
            scores[intent.value] = 0.1 + float(hits)
        arr = np.asarray(list(scores.values()), dtype=np.float64)
        exps = np.exp(arr - np.max(arr))
        probs = exps / np.sum(exps)
        return {k: float(p) for k, p in zip(scores.keys(), probs, strict=True)}
