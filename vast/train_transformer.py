"""Fine-tune DistilRoBERTa for phishing detection (runs on GPU; also works on CPU for a smoke test).

Self-contained on purpose: it needs only emails.parquet and the local model folder,
so the bundle copied to the GPU machine stays small.

Runs
  A  same splits as the TF-IDF model (fair comparison)
  B  A + 50% of Nazario (split by sender domain); the other 50% is an untouched test set

Outputs (in --out/<run>/):
  model/              fine-tuned weights + tokenizer (best epoch by validation F1)
  predictions.parquet row_id, split, source, label, prob
  train_log.json      per-epoch loss / validation F1, timings, hardware
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42


def sender_domain(s: str) -> str:
    s = (s or "").lower()
    return s.split("@")[-1].strip("> ") if "@" in s else f"nosender-{hash(s) % 1000}"


def build_splits(df: pd.DataFrame, run: str) -> pd.DataFrame:
    df = df.copy()
    df["row_id"] = np.arange(len(df))
    if run == "B":
        naz = df[df.source == "Nazario"]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
        train_idx, hold_idx = next(gss.split(naz, groups=naz.sender.map(sender_domain)))
        df.loc[naz.index[train_idx], "split"] = "train"
        df.loc[naz.index[hold_idx], "split"] = "nazario_holdout"
    return df


def batches(tok, texts, labels, bs, max_len, shuffle):
    order = np.random.permutation(len(texts)) if shuffle else np.arange(len(texts))
    data = [(texts[i], labels[i]) for i in order]

    def collate(items):
        enc = tok([t for t, _ in items], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([l for _, l in items])
        return enc
    return DataLoader(data, batch_size=bs, collate_fn=collate)


@torch.no_grad()
def predict(model, tok, texts, bs, max_len, device, amp_dtype):
    model.eval()
    probs = []
    for b in batches(tok, texts, [0] * len(texts), bs * 2, max_len, shuffle=False):
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**b).logits
        probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["A", "B"], default="A")
    ap.add_argument("--data", default="emails.parquet")
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--out", default="outputs_transformer")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=0, help="rows per split, for smoke tests")
    a = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    out = Path(a.out) / f"run_{a.run}"
    (out / "model").mkdir(parents=True, exist_ok=True)

    df = build_splits(pd.read_parquet(a.data, columns=["sender", "text", "label", "source", "split"]), a.run)
    if a.limit:
        df = pd.concat([g.sample(min(len(g), a.limit), random_state=SEED) for _, g in df.groupby("split")])
    tr, va = df[df.split == "train"], df[df.split == "val"]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(tr) / a.bs))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    log = {"run": a.run, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "args": vars(a), "n_train": len(tr), "n_val": len(va), "epochs": []}
    best_f1, t_start = -1.0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for i, b in enumerate(batches(tok, tr.text.tolist(), tr.label.tolist(), a.bs, a.max_len, shuffle=True)):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
            if i % 100 == 0:
                print(f"epoch {epoch} step {i} loss {np.mean(losses[-100:]):.4f}", flush=True)
        p_val = predict(model, tok, va.text.tolist(), a.bs, a.max_len, device, amp_dtype)
        f1 = f1_score(va.label, p_val >= 0.5)
        log["epochs"].append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": float(f1),
                              "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: loss {np.mean(losses):.4f} val F1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out / "model")
            tok.save_pretrained(out / "model")
    log["train_seconds"] = round(time.time() - t_start, 1)

    # Score every evaluation split with the best checkpoint.
    model = AutoModelForSequenceClassification.from_pretrained(out / "model").to(device)
    t0 = time.time()
    preds = []
    for split, g in df[df.split != "train"].groupby("split"):
        p = predict(model, tok, g.text.tolist(), a.bs, a.max_len, device, amp_dtype)
        preds.append(pd.DataFrame({"row_id": g.row_id.values, "split": split, "source": g.source.values,
                                   "label": g.label.values, "prob": p}))
        if g.label.nunique() > 1 or split == "nazario_holdout":
            log.setdefault("quick_metrics", {})[split] = {
                "n": len(g), "f1": float(f1_score(g.label, p >= 0.5)), "recall": float(((p >= 0.5) & (g.label == 1)).sum() / max(g.label.sum(), 1))}
    pd.concat(preds).to_parquet(out / "predictions.parquet", index=False)
    log["predict_seconds"] = round(time.time() - t0, 1)
    log["best_val_f1"] = best_f1
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("device", "best_val_f1", "train_seconds", "quick_metrics")}, indent=2))


if __name__ == "__main__":
    main()
