"""Evaluate every component and write metrics, figures and example reports to results/.

Sections
  1. Email classification: in-distribution test, held-out sources, external corpus
  2. URL classification: PhiUSIIL test vs independent Hannousse (2021) dataset
  3. XAI faithfulness (deletion test) and agreement with LIME
  4. RAG: retrieval category precision vs baselines, claim support with/without check
  5. Latency per stage and batch throughput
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
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from branches import email_url_scores, fusion_matrix, header_frame, url_frame
from config import FIG, MODELS, OUT, PROCESSED, SEED
from explain import text_attribution
from features import HEADER_FEATURES, URL_FEATURES
from pipeline import PhishSense
from rag import explain_with_evidence

random.seed(SEED)
np.random.seed(SEED)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
SET_NAMES = {"test": "In-distribution test", "heldout": "Held-out sources", "external": "External corpus"}
COLORS = ["#2a6f97", "#2c9c7a", "#7b5ea7", "#c97b2a", "#b8475a", "#6c757d"]


def metrics(y, p, t=0.5):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "fpr": fp / max(fp + tn, 1), "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"),
            "brier": brier_score_loss(y, p), "threshold": t}


# --------------------------------------------------------------------------- 1. emails
def email_eval(emails, ps, results):
    nb = joblib.load(MODELS / "text_tfidf_nb.joblib")
    emb_lr = joblib.load(MODELS / "text_minilm_lr.joblib") if (MODELS / "text_minilm_lr.joblib").exists() else None
    rows, preds = [], {}
    for split in ["test", "heldout", "external"]:
        d = emails[emails.split == split]
        y = d.label.values
        p_text = ps.text_model.predict_proba(d.text)[:, 1]
        p_head = ps.header_model.predict_proba(header_frame(d.sender, d.subject, d.body))[:, 1]
        p_url, has_url = email_url_scores(ps.url_model, d.body)
        p_fused = ps.fusion.predict_proba(fusion_matrix(p_text, p_head, p_url, has_url))[:, 1]
        models = {"TF-IDF + NaiveBayes (baseline)": (nb.predict_proba(d.text)[:, 1], 0.5),
                  "TF-IDF + LogReg (text branch)": (p_text, 0.5),
                  "Header XGBoost (header branch)": (p_head, 0.5),
                  "URL XGBoost max-score (URL branch)": (p_url, 0.5),
                  "PhishSense fusion": (p_fused, ps.threshold)}
        emb_path = MODELS / f"emb_{split}.npy"
        if emb_lr is not None and emb_path.exists():
            models["MiniLM embeddings + LogReg"] = (emb_lr.predict_proba(np.load(emb_path))[:, 1], 0.5)
        for name, (p, t) in models.items():
            rows.append({"set": SET_NAMES[split], "model": name, **metrics(y, p, t)})
        preds[split] = {"y": y, "fused": p_fused, "text": p_text, "source": d.source.values,
                        **{k: v[0] for k, v in models.items()}}
        # per-source recall/fpr for the held-out sets (shows where generalisation breaks)
        if split != "test":
            for src in sorted(set(d.source)):
                m = d.source.values == src
                yy, pp = y[m], p_fused[m]
                results.setdefault("per_source_fusion", {})[src] = {
                    "n": int(m.sum()), "phishing_share": float(yy.mean()),
                    "recall": float(recall_score(yy, pp >= ps.threshold, zero_division=0)) if yy.sum() else None,
                    "fpr": float(((pp >= ps.threshold) & (yy == 0)).sum() / max((yy == 0).sum(), 1)) if (yy == 0).any() else None}
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "metrics_email.csv", index=False)
    results["email"] = df.round(4).to_dict("records")
    return df, preds


# --------------------------------------------------------------------------- 2. URLs
def url_eval(urls, ps, results):
    """Cross-dataset matrix: train on PhiUSIIL only / Hannousse only / both, test on each test set."""
    from xgboost import XGBClassifier
    tr = urls[urls.split == "train"]
    trained = {"Combined (deployed)": ps.url_model}
    for src in ["PhiUSIIL", "Hannousse2021"]:
        t = tr[tr.source == src]
        trained[f"{src} only"] = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                                               n_jobs=8, random_state=SEED, eval_metric="logloss").fit(url_frame(t.url), t.label)
    lr = LogisticRegression(max_iter=3000).fit(np.log1p(url_frame(tr.url).clip(lower=0)), tr.label)
    rows, curves = [], {}
    for src in ["PhiUSIIL", "Hannousse2021"]:
        d = urls[(urls.split == "test") & (urls.source == src)]
        X = url_frame(d.url)
        for name, m in trained.items():
            p = m.predict_proba(X)[:, 1]
            rows.append({"set": f"{src} test", "model": f"URL XGBoost trained on {name}", **metrics(d.label.values, p)})
            if name.startswith("Combined"):
                curves[f"{src} test"] = (d.label.values, p)
        p_l = lr.predict_proba(np.log1p(X.clip(lower=0)))[:, 1]
        rows.append({"set": f"{src} test", "model": "URL LogReg trained on Combined (baseline)", **metrics(d.label.values, p_l)})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "metrics_url.csv", index=False)
    results["url"] = df.round(4).to_dict("records")
    return df, curves


def data_experiment(emails, results):
    """What does phishing-specific training data buy? Add half of Nazario (true phishing,
    not spam) to training and re-test on the other half + SpamAssassin."""
    from sklearn.base import clone
    base = joblib.load(MODELS / "text_tfidf_lr.joblib")
    tr = emails[emails.split == "train"]
    naz = emails[emails.source == "Nazario"].sample(frac=1, random_state=SEED)
    naz_in, naz_out = naz.iloc[: len(naz) // 2], naz.iloc[len(naz) // 2:]
    spam = emails[emails.source == "SpamAssasin"]
    test = emails[emails.split == "test"]
    aug = clone(base).fit(pd.concat([tr.text, naz_in.text]), np.r_[tr.label, naz_in.label])
    out = {}
    for name, m in [("train sources only", base), ("+ 50% Nazario phishing", aug)]:
        out[name] = {"nazario_holdout_recall": float((m.predict_proba(naz_out.text)[:, 1] >= 0.5).mean()),
                     "spamassassin_f1": float(f1_score(spam.label, m.predict_proba(spam.text)[:, 1] >= 0.5)),
                     "in_distribution_f1": float(f1_score(test.label, m.predict_proba(test.text)[:, 1] >= 0.5))}
    results["data_experiment_text_branch"] = out
    return out


# --------------------------------------------------------------------------- 3. XAI
def faithfulness(emails, ps, results, n=300, kmax=10):
    """Delete the top-k attributed terms vs k random terms; a faithful explanation
    should reduce P(phishing) much more than random deletion."""
    d = emails[(emails.split == "test") & (emails.label == 1)]
    p0 = ps.text_model.predict_proba(d.text)[:, 1]
    d = d[p0 >= 0.5].sample(min(n, (p0 >= 0.5).sum()), random_state=SEED)
    drops_top, drops_rand = np.zeros(kmax + 1), np.zeros(kmax + 1)
    for text in d.text:
        base = ps.text_model.predict_proba([text])[0, 1]
        attrs = [a for a in text_attribution(ps.text_model, text, k=60) if a["weight"] > 0]
        top_words = []
        for a in attrs:
            for w in a["cue"].split():
                if w not in top_words:
                    top_words.append(w)
        words = text.split()
        vocab = list(set(words))
        variants_top, variants_rand = [], []
        for k in range(kmax + 1):
            rm = set(top_words[:k])
            variants_top.append(" ".join(w for w in words if w not in rm))
            rr = set(random.sample(vocab, min(k, len(vocab))))
            variants_rand.append(" ".join(w for w in words if w not in rr))
        drops_top += base - ps.text_model.predict_proba(variants_top)[:, 1]
        drops_rand += base - ps.text_model.predict_proba(variants_rand)[:, 1]
    drops_top /= len(d)
    drops_rand /= len(d)
    results["xai_faithfulness"] = {"n_emails": int(len(d)), "k": list(range(kmax + 1)),
                                   "mean_prob_drop_top_k": drops_top.round(4).tolist(),
                                   "mean_prob_drop_random_k": drops_rand.round(4).tolist()}
    return drops_top, drops_rand


def lime_agreement(emails, ps, results, n=30):
    from lime.lime_text import LimeTextExplainer
    explainer = LimeTextExplainer(class_names=["legitimate", "phishing"], random_state=SEED)
    d = emails[(emails.split == "test") & (emails.label == 1)].sample(n, random_state=SEED)
    overlaps = []
    for i, text in enumerate(d.text):
        exp = explainer.explain_instance(text, ps.text_model.predict_proba, num_features=5, num_samples=500)
        lime_words = {w for w, wt in exp.as_list() if wt > 0}
        ours = []
        for a in text_attribution(ps.text_model, text, k=40):
            if a["weight"] > 0:
                ours += [w for w in a["cue"].split() if w not in ours]
        if lime_words:
            overlaps.append(len(lime_words & set(ours[:10])) / len(lime_words))
        if i == 0:
            exp.save_to_file(str(OUT / "lime_example.html"))
    results["lime_agreement"] = {"n_emails": n, "mean_share_of_lime_top5_in_our_top10": float(np.mean(overlaps))}


# --------------------------------------------------------------------------- 4. RAG
def rag_eval(emails, ps, results, n=300):
    d = emails[emails.split.isin(["test", "heldout"]) & (emails.label == 1)].sample(n, random_state=SEED)
    variants = {"RAG (semantic + category)": dict(use_category=True),
                "RAG (semantic only)": dict(use_category=False),
                "Random passage": dict(random_baseline=True)}
    stats = {v: {"claims": 0, "category_match": 0, "supported_nocheck": 0} for v in variants}
    with_check = {"claims": 0, "supported": 0, "refined": 0, "reports_with_citation": 0, "reports": 0}
    for _, r in d.iterrows():
        phish_cues, _ = ps.cues(r.subject, r.body, r.sender, r.text)
        for name, kw in variants.items():
            claims = explain_with_evidence(ps.kb, phish_cues, use_check=False, **kw)
            stats[name]["claims"] += len(claims)
            stats[name]["category_match"] += sum(c["source_id"] and ps.kb.by_id[c["source_id"]]["category"] == c["category"] for c in claims)
            stats[name]["supported_nocheck"] += sum(c["supported"] for c in claims)
        claims = explain_with_evidence(ps.kb, phish_cues, use_check=True)
        with_check["reports"] += 1
        with_check["claims"] += len(claims)
        with_check["supported"] += sum(c["supported"] for c in claims)
        with_check["refined"] += sum(c["refined"] for c in claims)
        with_check["reports_with_citation"] += int(any(c["supported"] for c in claims))
    out = {name: {"claims": s["claims"], "category_precision@1": s["category_match"] / max(s["claims"], 1),
                  "claim_support_rate": s["supported_nocheck"] / max(s["claims"], 1)} for name, s in stats.items()}
    out["RAG + evidence check (final)"] = {
        "claims": with_check["claims"],
        "claim_support_rate": with_check["supported"] / max(with_check["claims"], 1),
        "unsupported_claims_flagged": with_check["claims"] - with_check["supported"],
        "claims_needing_refinement": with_check["refined"],
        "reports_with_>=1_citation": with_check["reports_with_citation"] / with_check["reports"],
        "avg_claims_per_report": with_check["claims"] / with_check["reports"]}
    results["rag"] = {"n_phishing_emails": int(n), **out}
    return out


# --------------------------------------------------------------------------- 5. latency
def latency(emails, ps, results, n=200):
    d = emails[emails.split == "test"].sample(n, random_state=SEED)
    stages = {"classify": [], "explain": [], "rag": [], "total": []}
    for _, r in d.iterrows():
        out = ps.analyse(r.subject, r.body, r.sender)
        for k in stages:
            stages[k].append(out["latency_ms"][k])
    lat = {k: {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
               "mean_ms": float(np.mean(v))} for k, v in stages.items()}
    big = emails[emails.split == "heldout"].head(2000)
    t0 = time.perf_counter()
    p_text = ps.text_model.predict_proba(big.text)[:, 1]
    p_head = ps.header_model.predict_proba(header_frame(big.sender, big.subject, big.body))[:, 1]
    p_url, has = email_url_scores(ps.url_model, big.body)
    ps.fusion.predict_proba(fusion_matrix(p_text, p_head, p_url, has))
    lat["batch_classification_emails_per_sec"] = len(big) / (time.perf_counter() - t0)
    results["latency"] = lat
    return stages


# --------------------------------------------------------------------------- figures
def figures(emails, urls, email_df, preds, url_df, url_curves, drops, rag, stages, ps):
    # data overview
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    c = emails.groupby(["source", "label"]).size().unstack(fill_value=0)
    c.columns = ["legitimate", "phishing/spam"]
    c.plot.barh(stacked=True, ax=ax[0], color=[COLORS[1], COLORS[4]])
    ax[0].set_title("Emails used per source (after dedup + sampling)")
    s = emails.groupby(["split", "label"]).size().unstack(fill_value=0).loc[["train", "val", "test", "heldout", "external"]]
    s.columns = ["legitimate", "phishing/spam"]
    s.plot.bar(ax=ax[1], color=[COLORS[1], COLORS[4]], rot=0)
    ax[1].set_title("Emails per split")
    fig.tight_layout(); fig.savefig(FIG / "01_data_overview.png"); plt.close(fig)

    # model comparison
    piv = email_df.pivot(index="model", columns="set", values="f1")[list(SET_NAMES.values())]
    fig, ax = plt.subplots(figsize=(11, 5))
    piv.sort_values("In-distribution test").plot.barh(ax=ax, color=COLORS[:3])
    ax.set_xlabel("F1 (phishing class)"); ax.set_xlim(0, 1)
    ax.set_title("Email models: in-distribution vs unseen sources")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=7, padding=2)
    fig.tight_layout(); fig.savefig(FIG / "02_email_model_comparison_f1.png"); plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for (split, pr), col in zip(preds.items(), COLORS):
        fpr, tpr, _ = roc_curve(pr["y"], pr["fused"])
        ax.plot(fpr, tpr, color=col, label=f"{SET_NAMES[split]} (AUC {roc_auc_score(pr['y'], pr['fused']):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("PhishSense fusion ROC"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "03_roc_fusion.png"); plt.close(fig)

    # confusion matrices
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, (split, pr) in zip(ax, preds.items()):
        cm = confusion_matrix(pr["y"], pr["fused"] >= ps.threshold, labels=[0, 1])
        a.imshow(cm, cmap="Blues"); a.grid(False)
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks([0, 1], ["legit", "phish"]); a.set_yticks([0, 1], ["legit", "phish"])
        a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(SET_NAMES[split])
    fig.suptitle("Fusion confusion matrices"); fig.tight_layout(); fig.savefig(FIG / "04_confusion_fusion.png"); plt.close(fig)

    # calibration
    fig, ax = plt.subplots(figsize=(6, 5))
    for (split, pr), col in zip(preds.items(), COLORS):
        fy, fx = calibration_curve(pr["y"], pr["fused"], n_bins=10, strategy="quantile")
        ax.plot(fx, fy, "o-", color=col, label=SET_NAMES[split])
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("Predicted P(phishing)"); ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration of fused probability"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "05_calibration.png"); plt.close(fig)

    # URL generalisation: ROC of deployed model + cross-dataset F1 matrix
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.2]})
    for (name, (y, p)), col in zip(url_curves.items(), COLORS):
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, color=col, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="grey"); ax[0].legend(fontsize=8); ax[0].set_title("URL model (combined training) ROC")
    ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    u = url_df[url_df.model.str.startswith("URL XGBoost")].pivot(index="model", columns="set", values="f1")
    u.index = [i.replace("URL XGBoost trained on ", "train: ") for i in u.index]
    ax[1].imshow(u.values, cmap="RdYlGn", vmin=0.3, vmax=1); ax[1].grid(False)
    ax[1].set_xticks(range(u.shape[1]), [f"test:\n{c.replace(' test', '')}" for c in u.columns]); ax[1].set_yticks(range(u.shape[0]), u.index)
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            ax[1].text(j, i, f"{u.values[i, j]:.3f}", ha="center", va="center")
    ax[1].set_title("URL F1: cross-dataset generalisation")
    fig.tight_layout(); fig.savefig(FIG / "06_url_generalisation.png"); plt.close(fig)

    # global importance: text coefficients, URL and header mean |SHAP|
    import xgboost as xgb
    vec = ps.text_model.named_steps["tfidfvectorizer"]; coef = ps.text_model.named_steps["logisticregression"].coef_[0]
    names = vec.get_feature_names_out()
    top = np.r_[np.argsort(coef)[:12], np.argsort(coef)[-12:]]
    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    ax[0].barh(names[top], coef[top], color=[COLORS[1] if c < 0 else COLORS[4] for c in coef[top]])
    ax[0].set_title("Text branch: strongest terms\n(red = phishing, green = legitimate)")
    us = urls[urls.split == "test"].sample(3000, random_state=SEED)
    sh = np.abs(ps.url_model.get_booster().predict(xgb.DMatrix(url_frame(us.url)), pred_contribs=True)[:, :-1]).mean(0)
    o = np.argsort(sh)[-15:]
    ax[1].barh(np.array(URL_FEATURES)[o], sh[o], color=COLORS[0]); ax[1].set_title("URL branch: mean |SHAP|")
    es = emails[emails.split == "test"]
    hs = np.abs(ps.header_model.get_booster().predict(xgb.DMatrix(header_frame(es.sender, es.subject, es.body)), pred_contribs=True)[:, :-1]).mean(0)
    o = np.argsort(hs)
    ax[2].barh(np.array(HEADER_FEATURES)[o], hs[o], color=COLORS[2]); ax[2].set_title("Header branch: mean |SHAP|")
    fig.tight_layout(); fig.savefig(FIG / "07_global_feature_importance.png"); plt.close(fig)

    # faithfulness
    top_d, rand_d = drops
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(range(len(top_d)), top_d, "o-", color=COLORS[4], label="remove top-k attributed words")
    ax.plot(range(len(rand_d)), rand_d, "s--", color="grey", label="remove k random words")
    ax.set_xlabel("k words removed"); ax.set_ylabel("Mean drop in P(phishing)")
    ax.set_title("Explanation faithfulness (deletion test)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "08_xai_faithfulness.png"); plt.close(fig)

    # RAG
    names_r = [k for k in rag if "category_precision@1" in rag[k]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(names_r))
    ax.bar(x - 0.2, [rag[k]["category_precision@1"] for k in names_r], 0.4, label="retrieval category precision@1", color=COLORS[0])
    ax.bar(x + 0.2, [rag[k]["claim_support_rate"] for k in names_r], 0.4, label="claim support rate (no check)", color=COLORS[1])
    ax.axhline(rag["RAG + evidence check (final)"]["claim_support_rate"], color=COLORS[4], ls="--",
               label="support rate after evidence check + refine")
    ax.set_xticks(x, names_r); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("RAG evidence quality")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "09_rag_evaluation.png"); plt.close(fig)

    # latency
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([stages[k] for k in ["classify", "explain", "rag", "total"]], showfliers=False)
    ax.set_xticks([1, 2, 3, 4], ["classify", "explain (XAI)", "RAG + check", "total"])
    ax.set_ylabel("ms per email (CPU)"); ax.set_title("Single-email latency by stage")
    fig.tight_layout(); fig.savefig(FIG / "10_latency.png"); plt.close(fig)


def example_reports(emails, ps):
    lines = ["# Example PhishSense reports\n"]
    picks = pd.concat([emails[(emails.split == "heldout") & (emails.source == s)].sample(1, random_state=SEED)
                       for s in ["Nazario", "Nigerian_Fraud", "SpamAssasin"]] +
                      [emails[(emails.split == "test") & (emails.label == l)].sample(2, random_state=SEED) for l in (0, 1)])
    custom = [("URGENT: Your account has been suspended", "PayPal Security <alert@paypa1-secure.tk>",
               "Dear customer, we detected unusual activity. Verify your account within 24 hours or it will be locked. "
               "Click here: http://192.168.4.12/paypal.com/login/verify?id=8823", 1, "hand-written test")]
    rows = [(r.subject, r.sender, r.body, r.label, r.source) for r in picks.itertuples()] + custom
    for subject, sender, body, label, src in rows:
        out = ps.analyse(subject, body, sender)
        lines.append(f"## Source: {src} | true label: {'phishing/spam' if label else 'legitimate'}\n")
        lines.append(f"**Subject:** {str(subject)[:120]}  \n**Sender:** {str(sender)[:80]}  \n**Body (first 300 chars):** {str(body)[:300].replace(chr(10), ' ')}\n")
        lines.append("```\n" + out["report"] + "\n```")
        lines.append(f"Branch scores: {out['branch_scores']} | latency: {out['latency_ms']}\n")
    (OUT / "example_reports.md").write_text("\n".join(lines))


def summary_md(results):
    e = pd.DataFrame(results["email"])
    u = pd.DataFrame(results["url"])
    cols = ["set", "model", "n", "accuracy", "precision", "recall", "f1", "fpr", "roc_auc"]
    lat = results["latency"]
    rag = results["rag"]
    f = results["xai_faithfulness"]
    md = ["# PhishSense - results summary\n",
          "All numbers are produced by `src/evaluate.py` on the splits described in `data_summary.json`.\n",
          "## Email classification\n", e[cols].round(4).to_markdown(index=False), "\n",
          "## Fusion recall / FPR per unseen source\n", pd.DataFrame(results["per_source_fusion"]).T.round(4).to_markdown(), "\n",
          "## URL classification (cross-dataset)\n", u[cols].round(4).to_markdown(index=False), "\n",
          "## Data experiment: adding phishing-specific emails (text branch)\n",
          pd.DataFrame(results["data_experiment_text_branch"]).T.round(4).to_markdown(), "\n",
          "## Explainability\n",
          f"- Deletion test on {f['n_emails']} correctly flagged phishing emails: removing the top-5 attributed words lowers "
          f"P(phishing) by {f['mean_prob_drop_top_k'][5]:.3f} on average, versus {f['mean_prob_drop_random_k'][5]:.3f} for 5 random words.",
          f"- LIME agreement: {results['lime_agreement']['mean_share_of_lime_top5_in_our_top10']:.2f} of LIME's top positive words are in our top-10 attributed words "
          f"({results['lime_agreement']['n_emails']} emails).\n",
          "## RAG evidence\n", pd.DataFrame({k: v for k, v in rag.items() if isinstance(v, dict)}).T.round(4).to_markdown(), "\n",
          "## Latency (CPU, single email)\n",
          pd.DataFrame({k: v for k, v in lat.items() if isinstance(v, dict)}).T.round(1).to_markdown(),
          f"\n\nBatch classification throughput: {lat['batch_classification_emails_per_sec']:.0f} emails/s.\n"]
    (OUT / "results.md").write_text("\n".join(md))


def main():
    emails = pd.read_parquet(PROCESSED / "emails.parquet")
    urls = pd.read_parquet(PROCESSED / "urls.parquet")
    ps = PhishSense()
    results = {"fusion_threshold": ps.threshold}
    steps = []

    def step(name, fn, *a):
        t = time.time(); r = fn(*a); steps.append((name, round(time.time() - t, 1))); print(f"[done] {name} {steps[-1][1]}s", flush=True); return r

    email_df, preds = step("email eval", email_eval, emails, ps, results)
    url_df, url_curves = step("url eval", url_eval, urls, ps, results)
    step("data experiment", data_experiment, emails, results)
    drops = step("faithfulness", faithfulness, emails, ps, results)
    step("lime agreement", lime_agreement, emails, ps, results)
    rag = step("rag eval", rag_eval, emails, ps, results)
    stages = step("latency", latency, emails, ps, results)
    step("figures", figures, emails, urls, email_df, preds, url_df, url_curves, drops, rag, stages, ps)
    step("example reports", example_reports, emails, ps)
    results["eval_step_seconds"] = dict(steps)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    summary_md(results)
    print((OUT / "results.md").read_text())


if __name__ == "__main__":
    main()
