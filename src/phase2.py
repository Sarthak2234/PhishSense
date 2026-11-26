"""Phase 2: compare DistilRoBERTa with TF-IDF on identical email sets, train the
transformer fusion layers, and evaluate CPU latency, int8 agreement and explanation
faithfulness.

Inputs : models/transformer/outputs_transformer/run_{A,B}/ (from the GPU runs)
Outputs: models/{text_tfidf_lr_B, fusion_transformer, fusion_ensemble}.joblib
         results/metrics_phase2.csv, results/phase2_results.json, results/results_phase2.md
         results/figures/11_..14_*.png
"""
import json
import random

import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from branches import email_url_scores, ensemble_matrix, fusion_matrix, header_frame
from config import FIG, MODELS, OUT, PROCESSED, SEED
from evaluate import COLORS, metrics
from train import best_threshold
from transformer import RUN_DIR, DistilRoBERTaBranch

random.seed(SEED)
np.random.seed(SEED)
SETS = {"test": "In-distribution test", "spam_nig": "SpamAssassin + Nigerian (unseen)",
        "nazario": "Nazario unseen half (phishing only)", "external": "External Kaggle corpus"}


def main():
    emails = pd.read_parquet(PROCESSED / "emails.parquet")
    emails["row_id"] = np.arange(len(emails))
    raw = {r: pd.read_parquet(RUN_DIR / f"run_{r}" / "predictions.parquet") for r in "AB"}
    preds = {r: raw[r].set_index("row_id")["prob"] for r in "AB"}
    # Take Run B's split exactly as used on the GPU (recorded with its predictions): Nazario
    # rows scored as "nazario_holdout" are unseen; the remaining Nazario rows were trained on.
    holdout = set(raw["B"].loc[raw["B"].split == "nazario_holdout", "row_id"])
    split_b = emails.split.values.copy()
    naz = (emails.source == "Nazario").values
    split_b[naz] = np.where(emails.row_id[naz].isin(holdout), "nazario_holdout", "train")
    emails["split_b"] = split_b
    logs = {r: json.loads((RUN_DIR / f"run_{r}" / "train_log.json").read_text()) for r in "AB"}

    # Evaluation sets shared by every model.
    idx = {"test": emails.index[emails.split == "test"],
           "spam_nig": emails.index[emails.source.isin(["SpamAssasin", "Nigerian_Fraud"])],
           "nazario": emails.index[split_b == "nazario_holdout"],
           "external": emails.index[emails.split == "external"]}
    val = emails[emails.split == "val"]

    # ---- classic branches (Phase 1 models) --------------------------------
    tfidf_A = joblib.load(MODELS / "text_tfidf_lr.joblib")
    url_model = joblib.load(MODELS / "url_xgb.joblib")
    head_model = joblib.load(MODELS / "header_xgb.joblib")
    fusion_v1 = joblib.load(MODELS / "fusion_lr.joblib")

    # TF-IDF trained on exactly Run B's training data (fair comparison with DistilRoBERTa B).
    trB = emails[split_b == "train"]
    tfidf_B = clone(tfidf_A).fit(trB.text, trB.label)
    joblib.dump(tfidf_B, MODELS / "text_tfidf_lr_B.joblib")

    def branch_scores(d):
        p_head = head_model.predict_proba(header_frame(d.sender, d.subject, d.body))[:, 1]
        p_url, has = email_url_scores(url_model, d.body)
        return p_head, p_url, has

    # ---- fusion layers trained on validation predictions ------------------
    vh, vu, vhas = branch_scores(val)
    v_tr = preds["B"].loc[val.row_id].values
    v_tf = tfidf_B.predict_proba(val.text)[:, 1]
    fus_tr = LogisticRegression(max_iter=1000).fit(fusion_matrix(v_tr, vh, vu, vhas), val.label)
    tau_tr = best_threshold(val.label, fus_tr.predict_proba(fusion_matrix(v_tr, vh, vu, vhas))[:, 1])
    fus_en = LogisticRegression(max_iter=1000).fit(ensemble_matrix(v_tf, v_tr, vh, vu, vhas), val.label)
    tau_en = best_threshold(val.label, fus_en.predict_proba(ensemble_matrix(v_tf, v_tr, vh, vu, vhas))[:, 1])
    joblib.dump({"model": fus_tr, "threshold": tau_tr, "run": "B"}, MODELS / "fusion_transformer.joblib")
    joblib.dump({"model": fus_en, "threshold": tau_en, "run": "B"}, MODELS / "fusion_ensemble.joblib")
    results = {"fusion_transformer": {"threshold": tau_tr, "coef": dict(zip(["text_logit", "header_logit", "url_max", "has_url"], fus_tr.coef_[0].round(3).tolist()))},
               "fusion_ensemble": {"threshold": tau_en, "coef": dict(zip(["tfidf_logit", "transformer_logit", "header_logit", "url_max", "has_url"], fus_en.coef_[0].round(3).tolist()))},
               "training_logs": {r: {"epochs": logs[r]["epochs"], "train_seconds": logs[r]["train_seconds"],
                                     "n_train": logs[r]["n_train"], "device": logs[r]["device"]} for r in "AB"}}

    # ---- score every model on every shared set -----------------------------
    rows, by_set = [], {}
    for key, ix in idx.items():
        d = emails.loc[ix]
        y = d.label.values
        ph, pu, has = branch_scores(d)
        p_tfA, p_tfB = tfidf_A.predict_proba(d.text)[:, 1], tfidf_B.predict_proba(d.text)[:, 1]
        p_trA, p_trB = preds["A"].loc[d.row_id].values, preds["B"].loc[d.row_id].values
        models = {
            "TF-IDF + LR (base data)": (p_tfA, 0.5),
            "TF-IDF + LR (+ Nazario)": (p_tfB, 0.5),
            "DistilRoBERTa Run A (base data)": (p_trA, 0.5),
            "DistilRoBERTa Run B (+ Nazario)": (p_trB, 0.5),
            "Fusion v1 (TF-IDF base + header + URL)": (fusion_v1["model"].predict_proba(fusion_matrix(p_tfA, ph, pu, has))[:, 1], fusion_v1["threshold"]),
            "Fusion v2 (DistilRoBERTa B + header + URL)": (fus_tr.predict_proba(fusion_matrix(p_trB, ph, pu, has))[:, 1], tau_tr),
            "Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL)": (fus_en.predict_proba(ensemble_matrix(p_tfB, p_trB, ph, pu, has))[:, 1], tau_en),
        }
        for name, (p, t) in models.items():
            rows.append({"set": SETS[key], "model": name, **metrics(y, p, t)})
        by_set[key] = {name: p for name, (p, _) in models.items()} | {"y": y}
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "metrics_phase2.csv", index=False)
    results["metrics"] = df.round(4).to_dict("records")
    print(df[["set", "model", "n", "precision", "recall", "f1", "fpr", "roc_auc"]].round(4).to_string(index=False))

    # ---- CPU latency and int8 agreement -----------------------------------
    br_fp = DistilRoBERTaBranch("B", quantize=False)
    br_q = DistilRoBERTaBranch("B", quantize=True)
    sample = emails.loc[idx["test"]].sample(100, random_state=SEED)
    lat = {}
    for name, fn in [("TF-IDF + LR", lambda t: tfidf_A.predict_proba([t])),
                     ("DistilRoBERTa fp32", lambda t: br_fp.predict_proba([t])),
                     ("DistilRoBERTa int8", lambda t: br_q.predict_proba([t]))]:
        fn(sample.text.iloc[0])
        ts = []
        for t in sample.text:
            s = time.perf_counter(); fn(t); ts.append((time.perf_counter() - s) * 1e3)
        lat[name] = {"p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
    for m in ["integrated_gradients", "grad_x_input"]:
        ts = []
        for t in sample.text.iloc[:20]:
            s = time.perf_counter(); br_fp.attribution(t, method=m, steps=8); ts.append((time.perf_counter() - s) * 1e3)
        lat[f"Attribution: {m}"] = {"p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
    agree = pd.concat([emails.loc[idx[k]].sample(250, random_state=SEED) for k in ["test", "spam_nig", "nazario", "external"]])
    p_fp, p_q = br_fp.predict_proba(agree.text)[:, 1], br_q.predict_proba(agree.text)[:, 1]
    p_gpu = preds["B"].loc[agree.row_id].values
    results["int8_agreement"] = {"n": len(agree),
                                 "label_agreement_int8_vs_fp32": float(((p_fp >= .5) == (p_q >= .5)).mean()),
                                 "mean_abs_prob_diff_int8_vs_fp32": float(np.abs(p_fp - p_q).mean()),
                                 "label_agreement_cpu_fp32_vs_gpu": float(((p_fp >= .5) == (p_gpu >= .5)).mean())}
    results["latency"] = lat
    print(json.dumps(results["int8_agreement"], indent=1), json.dumps(lat, indent=1))

    # ---- explanation faithfulness for the transformer ----------------------
    ph_test = emails.loc[idx["test"]]
    ph_test = ph_test[(ph_test.label == 1)]
    ph_test = ph_test[preds["B"].loc[ph_test.row_id].values >= 0.5].sample(100, random_state=SEED)
    kmax = 10
    drops = {m: np.zeros(kmax + 1) for m in ["integrated_gradients", "grad_x_input", "random"]}
    for text in ph_test.text:
        base = br_q.predict_proba([text])[0, 1]
        words = text.split()
        vocab = list({w.strip(".,;:!?\"'()[]{}").lower() for w in words} - {""})
        rankings = {m: [a["cue"] for a in br_fp.attribution(text, k=40, method=m, steps=8) if a["weight"] > 0]
                    for m in ["integrated_gradients", "grad_x_input"]}
        rankings["random"] = random.sample(vocab, len(vocab))
        variants = []
        for m in drops:
            for k in range(kmax + 1):
                rm = set(rankings[m][:k])
                variants.append(" ".join(w for w in words if w.strip(".,;:!?\"'()[]{}").lower() not in rm))
        p = br_q.predict_proba(variants)[:, 1].reshape(len(drops), kmax + 1)
        for i, m in enumerate(drops):
            drops[m] += base - p[i]
    for m in drops:
        drops[m] /= len(ph_test)
    results["transformer_faithfulness"] = {"n_emails": len(ph_test), "k": list(range(kmax + 1)),
                                           **{f"mean_prob_drop_{m}": drops[m].round(4).tolist() for m in drops}}
    print({m: round(float(drops[m][5]), 4) for m in drops})

    # ---- LIME agreement with Integrated Gradients ---------------------------
    from lime.lime_text import LimeTextExplainer
    lime = LimeTextExplainer(class_names=["legitimate", "phishing"], random_state=SEED)
    overlaps = []
    for text in ph_test.text.iloc[:15]:
        exp = lime.explain_instance(text, lambda t: br_q.predict_proba(t), num_features=5, num_samples=300)
        lw = {w.lower() for w, wt in exp.as_list() if wt > 0}
        ours = [a["cue"] for a in br_fp.attribution(text, k=40, steps=8) if a["weight"] > 0][:10]
        if lw:
            overlaps.append(len(lw & set(ours)) / len(lw))
    results["transformer_lime_agreement"] = {"n_emails": 15, "mean_share_of_lime_top5_in_ig_top10": float(np.mean(overlaps))}
    print(results["transformer_lime_agreement"])

    (OUT / "phase2_results.json").write_text(json.dumps(results, indent=2, default=float))
    figures(df, results, lat, drops, logs)
    summary(df, results)


def figures(df, results, lat, drops, logs):
    order = ["TF-IDF + LR (base data)", "TF-IDF + LR (+ Nazario)", "DistilRoBERTa Run A (base data)",
             "DistilRoBERTa Run B (+ Nazario)", "Fusion v1 (TF-IDF base + header + URL)",
             "Fusion v2 (DistilRoBERTa B + header + URL)", "Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL)"]
    short = ["TF-IDF\n(base)", "TF-IDF\n(+Nazario)", "DistilRoBERTa\nRun A", "DistilRoBERTa\nRun B",
             "Fusion v1", "Fusion v2", "Fusion v3"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), sharey=True)
    for ax, (key, title) in zip(axes, SETS.items()):
        metric = "recall" if key == "nazario" else "f1"
        vals = [df[(df.set == title) & (df.model == m)][metric].iloc[0] for m in order]
        bars = ax.barh(short, vals, color=[COLORS[0]] * 2 + [COLORS[4]] * 2 + [COLORS[2]] * 3)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        ax.set_xlim(0.4 if key != "nazario" else 0.0, 1.03)
        ax.set_title(f"{title}\n({'recall' if metric == 'recall' else 'F1'})", fontsize=10)
        ax.invert_yaxis()
    fig.suptitle("TF-IDF vs DistilRoBERTa vs fusion on identical email sets (blue = TF-IDF, red = DistilRoBERTa, purple = fusion)")
    fig.tight_layout(); fig.savefig(FIG / "11_text_models_comparison.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    pts = {"TF-IDF + LR": ("TF-IDF + LR (+ Nazario)", lat["TF-IDF + LR"]["p50_ms"]),
           "DistilRoBERTa fp32": ("DistilRoBERTa Run B (+ Nazario)", lat["DistilRoBERTa fp32"]["p50_ms"]),
           "DistilRoBERTa int8": ("DistilRoBERTa Run B (+ Nazario)", lat["DistilRoBERTa int8"]["p50_ms"])}
    unseen = [SETS["spam_nig"], SETS["external"]]
    for (label, (model, ms)), col in zip(pts.items(), COLORS):
        f1 = df[(df.model == model) & df.set.isin(unseen)].f1.mean()
        ax.scatter(ms, f1, s=90, color=col, label=f"{label}: {ms:.1f} ms, F1 {f1:.3f}")
    ax.set_xscale("log"); ax.set_xlabel("CPU latency per email (ms, log scale)"); ax.set_ylabel("Mean F1 on unseen sets")
    ax.set_title("Accuracy vs CPU latency (text branch only)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "12_accuracy_vs_latency.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r, col in zip("AB", [COLORS[0], COLORS[4]]):
        ep = logs[r]["epochs"]
        ax[0].plot([e["epoch"] for e in ep], [e["train_loss"] for e in ep], "o-", color=col, label=f"Run {r}")
        ax[1].plot([e["epoch"] for e in ep], [e["val_f1"] for e in ep], "o-", color=col, label=f"Run {r}")
    ax[0].set_title("Training loss per epoch"); ax[1].set_title("Validation F1 per epoch")
    for a in ax:
        a.set_xlabel("epoch"); a.set_xticks([1, 2, 3]); a.legend()
    fig.tight_layout(); fig.savefig(FIG / "13_transformer_training_curves.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (m, d), col, st in zip(drops.items(), [COLORS[4], COLORS[0], "grey"], ["o-", "^-", "s--"]):
        ax.plot(range(len(d)), d, st, color=col, label={"integrated_gradients": "remove top-k (Integrated Gradients)",
                                                          "grad_x_input": "remove top-k (gradient x input)",
                                                          "random": "remove k random words"}[m])
    ax.set_xlabel("k words removed"); ax.set_ylabel("Mean drop in P(phishing)")
    ax.set_title("DistilRoBERTa explanation faithfulness"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "14_transformer_faithfulness.png"); plt.close(fig)


def summary(df, results):
    cols = ["set", "model", "n", "accuracy", "precision", "recall", "f1", "fpr", "roc_auc"]
    f = results["transformer_faithfulness"]
    md = ["# PhishSense Phase 2 - DistilRoBERTa results\n",
          "Produced by `src/phase2.py`. Every model is scored on identical email sets.\n",
          "## Classification\n", df[cols].round(4).to_markdown(index=False), "\n",
          "## Fusion weights\n", "```\n" + json.dumps({k: results[k] for k in ("fusion_transformer", "fusion_ensemble")}, indent=2) + "\n```\n",
          "## CPU latency (single email)\n", pd.DataFrame(results["latency"]).T.round(1).to_markdown(), "\n",
          "## int8 quantisation agreement\n", "```\n" + json.dumps(results["int8_agreement"], indent=2) + "\n```\n",
          "## Explanation faithfulness (DistilRoBERTa, deletion test)\n",
          f"Top-5 removal on {f['n_emails']} phishing emails: Integrated Gradients {f['mean_prob_drop_integrated_gradients'][5]:.3f}, "
          f"gradient x input {f['mean_prob_drop_grad_x_input'][5]:.3f}, random {f['mean_prob_drop_random'][5]:.3f}.\n",
          f"LIME agreement: {results['transformer_lime_agreement']['mean_share_of_lime_top5_in_ig_top10']:.2f} of LIME's top-5 words are in the IG top-10.\n",
          "## Training\n", "```\n" + json.dumps(results["training_logs"], indent=2) + "\n```\n"]
    (OUT / "results_phase2.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
