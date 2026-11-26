"""Train all branches (text, URL, header), the fusion layer and the comparison baselines.

Models are deliberately light: sparse linear models and gradient-boosted trees
answer in milliseconds on a CPU and need no GPU to retrain.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from branches import email_url_scores, fusion_matrix, header_frame, url_frame
from config import EMBED_MODEL, MODELS, OUT, PROCESSED, SEED


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def embed(texts, cache_name):
    """MiniLM sentence embeddings (cached to disk) for the dense-embedding comparison model."""
    path = MODELS / f"emb_{cache_name}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    model.max_seq_length = 128
    vecs = model.encode(list(texts), batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    np.save(path, vecs)
    return vecs


def main(with_embeddings=True):
    log = {}
    emails = pd.read_parquet(PROCESSED / "emails.parquet")
    urls = pd.read_parquet(PROCESSED / "urls.parquet")
    tr, va = emails[emails.split == "train"], emails[emails.split == "val"]

    # ---- URL branch -------------------------------------------------------
    t0 = time.time()
    utr = urls[urls.split == "train"]
    url_model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
                              colsample_bytree=0.9, tree_method="hist", n_jobs=8, random_state=SEED,
                              eval_metric="logloss")
    url_model.fit(url_frame(utr.url), utr.label)
    log["url_train_sec"] = round(time.time() - t0, 1)
    joblib.dump(url_model, MODELS / "url_xgb.joblib")

    # ---- Text branch (main) + baseline -----------------------------------
    t0 = time.time()
    text_model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=100_000, sublinear_tf=True),
        LogisticRegression(C=8, max_iter=3000, solver="liblinear"),
    )
    text_model.fit(tr.text, tr.label)
    log["text_train_sec"] = round(time.time() - t0, 1)
    joblib.dump(text_model, MODELS / "text_tfidf_lr.joblib")

    nb = make_pipeline(TfidfVectorizer(min_df=3, max_features=50_000), ComplementNB())
    nb.fit(tr.text, tr.label)
    joblib.dump(nb, MODELS / "text_tfidf_nb.joblib")

    # ---- Header / metadata branch ----------------------------------------
    t0 = time.time()
    header_model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, tree_method="hist",
                                 n_jobs=8, random_state=SEED, eval_metric="logloss")
    header_model.fit(header_frame(tr.sender, tr.subject, tr.body), tr.label)
    log["header_train_sec"] = round(time.time() - t0, 1)
    joblib.dump(header_model, MODELS / "header_xgb.joblib")

    # ---- Fusion (trained on validation predictions = out-of-sample) ------
    p_text = text_model.predict_proba(va.text)[:, 1]
    p_head = header_model.predict_proba(header_frame(va.sender, va.subject, va.body))[:, 1]
    p_url, has_url = email_url_scores(url_model, va.body)
    fusion = LogisticRegression(C=1.0, max_iter=1000)
    fusion.fit(fusion_matrix(p_text, p_head, p_url, has_url), va.label)
    p_fused = fusion.predict_proba(fusion_matrix(p_text, p_head, p_url, has_url))[:, 1]
    tau = best_threshold(va.label, p_fused)
    joblib.dump({"model": fusion, "threshold": tau}, MODELS / "fusion_lr.joblib")
    log["fusion_threshold"] = tau
    log["fusion_coefficients"] = dict(zip(["text_logit", "header_logit", "url_max", "has_url"],
                                          np.round(fusion.coef_[0], 3).tolist()))

    # ---- Dense-embedding comparison (MiniLM + LR) --------------------------
    if with_embeddings:
        t0 = time.time()
        emb_lr = LogisticRegression(C=4, max_iter=3000)
        emb_lr.fit(embed(tr.text, "train"), tr.label)
        joblib.dump(emb_lr, MODELS / "text_minilm_lr.joblib")
        log["minilm_train_sec_incl_encoding"] = round(time.time() - t0, 1)

    (OUT / "training_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main(with_embeddings="--no-emb" not in sys.argv)
