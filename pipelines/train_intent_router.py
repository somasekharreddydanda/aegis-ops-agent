"""Train and compare Intent Router models: Keyword Prior vs. Calibrated TF-IDF LR vs. LoRA/PEFT Transformer."""

from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import DistilBertConfig, DistilBertForSequenceClassification
from configs.settings import PROJECT_ROOT, get_settings
from aegis_ops.routing.intent_classifier import (
    CalibratedTfidfLinearModel,
    IntentRouterClassifier,
    tokenize_ngrams,
)


def compute_classification_metrics(y_true: list[str], y_pred: list[str]) -> tuple[float, float]:
    """Compute Accuracy and Macro-F1 without external compiled extensions."""
    labels = sorted(set(y_true) | set(y_pred))
    correct = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == yp)
    acc = correct / max(1, len(y_true))
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == lbl and yp != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(acc, 4), round(sum(f1s) / max(1, len(f1s)), 4)


def load_ticket_splits(path: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    x_train, y_train, x_test, y_test = [], [], [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = f"{row['subject']} {row['body']}"
            if row["split"] == "train":
                x_train.append(text)
                y_train.append(row["intent"])
            else:
                x_test.append(text)
                y_test.append(row["intent"])
    return x_train, y_train, x_test, y_test


def train_calibrated_linear(
    x_train: list[str], y_train: list[str], classes: list[str], max_features: int = 6000
) -> CalibratedTfidfLinearModel:
    """Train L2-regularized Multinomial Logistic Regression with temperature scaling in PyTorch."""
    torch.manual_seed(42)
    doc_freq: Counter[str] = Counter()
    for txt in x_train:
        doc_freq.update(set(tokenize_ngrams(txt)))
    common = doc_freq.most_common(max_features)
    vocab = {term: idx for idx, (term, _) in enumerate(common)}
    n_docs = len(x_train)
    idf = np.array(
        [math.log((1.0 + n_docs) / (1.0 + doc_freq[t])) + 1.0 for t, _ in common],
        dtype=np.float32,
    )

    label2id = {lbl: idx for idx, lbl in enumerate(classes)}
    model = CalibratedTfidfLinearModel(
        vocab=vocab,
        idf=idf,
        weights=np.zeros((len(classes), len(vocab)), dtype=np.float32),
        bias=np.zeros((len(classes),), dtype=np.float32),
        classes=classes,
        temperature=1.0,
    )
    x_mat = torch.tensor(model.vectorize(x_train), dtype=torch.float32)
    y_vec = torch.tensor([label2id[y] for y in y_train], dtype=torch.long)

    # Hold out 15% of train for temperature calibration
    val_n = max(16, int(0.15 * len(x_train)))
    x_tr, x_val = x_mat[:-val_n], x_mat[-val_n:]
    y_tr, y_val = y_vec[:-val_n], y_vec[-val_n:]

    linear = torch.nn.Linear(len(vocab), len(classes))
    opt = torch.optim.LBFGS(linear.parameters(), lr=0.8, max_iter=60)

    def closure():
        opt.zero_grad()
        logits = linear(x_tr)
        loss = F.cross_entropy(logits, y_tr) + 1e-3 * sum(p.pow(2).sum() for p in linear.parameters())
        loss.backward()
        return loss

    opt.step(closure)

    # Calibrate softmax temperature on validation slice
    with torch.no_grad():
        val_logits = linear(x_val)
    temp = torch.nn.Parameter(torch.ones(1))
    t_opt = torch.optim.LBFGS([temp], lr=0.1, max_iter=30)

    def t_closure():
        t_opt.zero_grad()
        loss = F.cross_entropy(val_logits / temp.clamp(min=0.2, max=5.0), y_val)
        loss.backward()
        return loss

    t_opt.step(t_closure)

    model.weights = linear.weight.detach().cpu().numpy().astype(np.float32)
    model.bias = linear.bias.detach().cpu().numpy().astype(np.float32)
    model.temperature = float(temp.clamp(min=0.2, max=5.0).item())
    return model


def build_vocab(texts: list[str], max_vocab: int = 3000) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        for tok in text.lower().split():
            cleaned = tok.strip(".,!?:;()[]{}\"'")
            if cleaned:
                counts[cleaned] += 1
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2}
    for tok, _ in counts.most_common(max_vocab - len(vocab)):
        vocab[tok] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
    unk = vocab["[UNK]"]
    cls = vocab["[CLS]"]
    pad = vocab["[PAD]"]
    ids_list, mask_list = [], []
    for text in texts:
        toks = [tok.strip(".,!?:;()[]{}\"'") for tok in text.lower().split()][: max_len - 1]
        ids = [cls] + [vocab.get(t, unk) for t in toks]
        mask = [1] * len(ids)
        while len(ids) < max_len:
            ids.append(pad)
            mask.append(0)
        ids_list.append(ids)
        mask_list.append(mask)
    return torch.tensor(ids_list, dtype=torch.long), torch.tensor(mask_list, dtype=torch.long)


def train_and_benchmark() -> dict:
    settings = get_settings()
    tickets_path = settings.data_dir / "tickets" / "synthetic_tickets.jsonl"
    if not tickets_path.exists():
        from pipelines.generate_datasets import generate_all

        generate_all(settings.data_dir)

    x_train, y_train, x_test, y_test = load_ticket_splits(tickets_path)
    out_dir = settings.router_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted(set(y_train))

    # 1. Baseline: Keyword Prior
    fallback = IntentRouterClassifier(model_dir=None)
    t0 = time.perf_counter()
    kw_preds = [fallback.predict(t).intent.value for t in x_test]
    kw_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(x_test))
    kw_acc, kw_f1 = compute_classification_metrics(y_test, kw_preds)

    # 2. Calibrated TF-IDF + Multinomial Logistic Regression
    linear_model = train_calibrated_linear(x_train, y_train, classes)
    linear_model.save(out_dir / "tfidf_calibrated.npz")
    t0 = time.perf_counter()
    lr_preds = linear_model.predict(x_test)
    lr_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(x_test))
    lr_acc, lr_f1 = compute_classification_metrics(y_test, lr_preds)

    # 3. LoRA / PEFT DistilBERT Sequence Classifier
    torch.manual_seed(42)
    label2id = {lbl: idx for idx, lbl in enumerate(classes)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    vocab = build_vocab(x_train)

    x_tr_ids, x_tr_mask = encode_texts(x_train, vocab)
    y_tr_t = torch.tensor([label2id[y] for y in y_train], dtype=torch.long)
    x_te_ids, x_te_mask = encode_texts(x_test, vocab)

    model_cfg = DistilBertConfig(
        vocab_size=len(vocab),
        max_position_embeddings=128,
        n_layers=2,
        n_heads=4,
        dim=128,
        hidden_dim=256,
        num_labels=len(classes),
        dropout=0.1,
    )
    base_model = DistilBertForSequenceClassification(model_cfg)
    lora_dir = out_dir / "lora_peft"
    base_dir = lora_dir / "base_model"
    base_dir.mkdir(parents=True, exist_ok=True)
    # Persist clean un-adapted base weights before get_peft_model mutates modules in-place
    base_model.save_pretrained(str(base_dir))

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_lin", "v_lin"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=3e-3, weight_decay=0.01)
    loader = DataLoader(TensorDataset(x_tr_ids, x_tr_mask, y_tr_t), batch_size=32, shuffle=True)
    peft_model.train()
    for _epoch in range(10):
        for b_ids, b_mask, b_y in loader:
            optimizer.zero_grad()
            out = peft_model(input_ids=b_ids, attention_mask=b_mask, labels=b_y)
            out.loss.backward()
            optimizer.step()

    peft_model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = peft_model(input_ids=x_te_ids, attention_mask=x_te_mask).logits
        pred_ids = torch.argmax(logits, dim=-1).tolist()
    lora_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(x_test))
    lora_preds = [id2label[idx] for idx in pred_ids]
    lora_acc, lora_f1 = compute_classification_metrics(y_test, lora_preds)

    lora_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(lora_dir))
    (lora_dir / "vocab.json").write_text(
        json.dumps({"token_to_id": vocab, "id_to_label": id2label}, indent=2),
        encoding="utf-8",
    )
    (lora_dir / "router_meta.json").write_text(
        json.dumps(
            {
                "base_arch": "local_distilbert",
                "model_config": {
                    "vocab_size": len(vocab),
                    "max_position_embeddings": 128,
                    "n_layers": 2,
                    "n_heads": 4,
                    "dim": 128,
                    "hidden_dim": 256,
                    "num_labels": len(classes),
                    "dropout": 0.1,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "num_classes": len(classes),
        "models": {
            "keyword_prior": {
                "accuracy": kw_acc,
                "macro_f1": kw_f1,
                "mean_latency_ms": round(kw_ms, 3),
            },
            "tfidf_calibrated_lr": {
                "accuracy": lr_acc,
                "macro_f1": lr_f1,
                "mean_latency_ms": round(lr_ms, 3),
            },
            "lora_peft_distilbert": {
                "accuracy": lora_acc,
                "macro_f1": lora_f1,
                "mean_latency_ms": round(lora_ms, 3),
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": round(100.0 * trainable_params / total_params, 2),
            },
        },
    }

    results_dir = PROJECT_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "intent_router_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = train_and_benchmark()
    print(json.dumps(res, indent=2))
