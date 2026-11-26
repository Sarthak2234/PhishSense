"""Shared helpers that turn raw emails into the inputs of each model branch."""
import numpy as np
import pandas as pd

from features import HEADER_FEATURES, URL_FEATURES, extract_urls, header_features, url_features


def url_frame(urls) -> pd.DataFrame:
    return pd.DataFrame([url_features(u) for u in urls], columns=URL_FEATURES)


def header_frame(senders, subjects, bodies) -> pd.DataFrame:
    rows = [header_features(s, j, b) for s, j, b in zip(senders, subjects, bodies)]
    return pd.DataFrame(rows, columns=HEADER_FEATURES)


def email_url_scores(url_model, bodies):
    """Score every URL found in each email with the URL model; return (max score, has_url)."""
    owner, urls = [], []
    for i, b in enumerate(bodies):
        for u in extract_urls(b)[:20]:
            owner.append(i)
            urls.append(u)
    best = np.zeros(len(bodies))
    has = np.zeros(len(bodies))
    if urls:
        p = url_model.predict_proba(url_frame(urls))[:, 1]
        for i, s in zip(owner, p):
            best[i] = max(best[i], s)
            has[i] = 1
    return best, has


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


FUSION_FEATURES = ["text_logit", "header_logit", "url_max", "has_url"]


def fusion_matrix(p_text, p_header, p_url, has_url) -> pd.DataFrame:
    return pd.DataFrame({
        "text_logit": _logit(np.asarray(p_text)),
        "header_logit": _logit(np.asarray(p_header)),
        "url_max": np.asarray(p_url),
        "has_url": np.asarray(has_url),
    })[FUSION_FEATURES]


def ensemble_matrix(p_tfidf, p_transformer, p_header, p_url, has_url) -> pd.DataFrame:
    """Fusion v3 inputs: both text models plus the header and URL branches."""
    X = fusion_matrix(p_transformer, p_header, p_url, has_url)
    X.insert(0, "tfidf_logit", _logit(np.asarray(p_tfidf)))
    return X
