"""Faithfulness of DistilRoBERTa explanations measured in logit space.

The fine-tuned transformer is very confident (P(phishing) often > 0.999), so deleting a
few words barely moves the probability even when the explanation is right. The logit
(log-odds) does not saturate, so the deletion test is repeated on the logit of P(phishing).
Updates results/phase2_results.json and figure 14.
"""
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, OUT, PROCESSED, SEED
from evaluate import COLORS
from transformer import RUN_DIR, DistilRoBERTaBranch

STRIP = ".,;:!?\"'()[]{}"


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main(n=60, kmax=10):
    random.seed(SEED)
    emails = pd.read_parquet(PROCESSED / "emails.parquet")
    emails["row_id"] = np.arange(len(emails))
    pred = pd.read_parquet(RUN_DIR / "run_B" / "predictions.parquet").set_index("row_id")["prob"]
    d = emails[(emails.split == "test") & (emails.label == 1)]
    d = d[pred.loc[d.row_id].values >= 0.5].sample(n, random_state=SEED)
    full = DistilRoBERTaBranch("B", quantize=False)
    methods = ["integrated_gradients", "grad_x_input", "random"]
    drops = {m: np.zeros(kmax + 1) for m in methods}
    for text in d.text:
        words = text.split()
        vocab = list({w.strip(STRIP).lower() for w in words} - {""})
        rank = {m: [a["cue"] for a in full.attribution(text, k=40, method=m, steps=8) if a["weight"] > 0]
                for m in methods[:2]}
        rank["random"] = random.sample(vocab, len(vocab))
        variants = [text]
        for m in methods:
            for k in range(1, kmax + 1):
                rm = set(rank[m][:k])
                variants.append(" ".join(w for w in words if w.strip(STRIP).lower() not in rm))
        lg = logit(full.predict_proba(variants)[:, 1])
        base, rest = lg[0], lg[1:].reshape(len(methods), kmax)
        for i, m in enumerate(methods):
            drops[m][1:] += base - rest[i]
    for m in methods:
        drops[m] /= n
    res = json.loads((OUT / "phase2_results.json").read_text())
    res["transformer_faithfulness_logit"] = {"n_emails": n, "k": list(range(kmax + 1)),
                                             **{f"mean_logit_drop_{m}": drops[m].round(4).tolist() for m in methods}}
    (OUT / "phase2_results.json").write_text(json.dumps(res, indent=2, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = {"integrated_gradients": "Integrated Gradients", "grad_x_input": "gradient x input", "random": "random words"}
    prob = res["transformer_faithfulness"]
    for m, col, st in zip(methods, [COLORS[4], COLORS[0], "grey"], ["o-", "^-", "s--"]):
        ax[0].plot(prob["k"], prob[f"mean_prob_drop_{m}"], st, color=col, label=labels[m])
        ax[1].plot(range(kmax + 1), drops[m], st, color=col, label=labels[m])
    ax[0].set_title(f"Drop in P(phishing) ({prob['n_emails']} emails)")
    ax[1].set_title(f"Drop in logit of P(phishing) ({n} emails)")
    for a in ax:
        a.set_xlabel("k top-attributed words removed"); a.legend(fontsize=8)
    fig.suptitle("DistilRoBERTa explanation faithfulness (deletion test)")
    fig.tight_layout(); fig.savefig(FIG / "14_transformer_faithfulness.png"); plt.close(fig)
    print({m: [round(float(drops[m][k]), 3) for k in (1, 5, 10)] for m in methods})


if __name__ == "__main__":
    main()
