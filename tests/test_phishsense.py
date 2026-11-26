"""Checks that each part of PhishSense is implemented correctly.

Run from the project folder:  .venv/bin/python -m pytest -v tests
Data/model tests are skipped until preprocess.py / train.py / evaluate.py have run.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FIG, KB_DIR, MODELS, OUT, PROCESSED  # noqa: E402
from features import clean_text, extract_urls, header_features, url_features  # noqa: E402

PHISH = dict(subject="URGENT: Your account has been suspended",
             sender="PayPal Security <alert@paypa1-secure.tk>",
             body="Dear customer, we detected unusual activity. Verify your account within 24 hours "
                  "or it will be locked. Click here: http://192.168.4.12/paypal.com/login/verify?id=8823")
LEGIT = dict(subject="Minutes from Tuesday meeting", sender="John Smith <john.smith@company.com>",
             body="Hi team, the minutes from Tuesday are below. Please review the action items before "
                  "our next sync on Friday. Thanks, John")

needs_data = pytest.mark.skipif(not (PROCESSED / "emails.parquet").exists(), reason="run preprocess.py first")
needs_models = pytest.mark.skipif(not (MODELS / "fusion_lr.joblib").exists(), reason="run train.py first")
needs_eval = pytest.mark.skipif(not (OUT / "metrics.json").exists(), reason="run evaluate.py first")


# ---------------------------------------------------------------- feature extraction
def test_url_features_detect_ip_at_and_port():
    f = url_features("http://192.168.0.1:8080/login@evil/verify")
    assert f["has_ip"] == 1 and f["has_at"] == 1 and f["has_port"] == 1
    assert f["phish_words"] >= 2


def test_url_features_ignore_scheme_and_www():
    # prevents the PhiUSIIL 'https://www.' shortcut from leaking into the model
    assert url_features("https://www.example.com/a") == url_features("http://example.com/a")


def test_url_features_flags():
    assert url_features("http://bit.ly/abc")["shortener"] == 1
    assert url_features("http://xn--pypal-4ve.com")["punycode"] == 1
    assert url_features("http://secure-login.example.tk/paypal/signin")["brand_not_in_domain"] == 1
    assert url_features("https://www.paypal.com/signin")["brand_not_in_domain"] == 0
    assert url_features("http://free-prize.xyz")["suspicious_tld"] == 1


def test_clean_text_masks_urls_emails_numbers_and_html():
    t = clean_text("Hello", "<b>Pay</b> 500 to bob@x.com at http://x.com/p now")
    assert "urltoken" in t and "emailtoken" in t and "numtoken" in t
    assert "<b>" not in t and "http" not in t and t == t.lower()


def test_extract_urls():
    assert extract_urls("see http://a.com/x, and www.b.org.") == ["http://a.com/x", "www.b.org"]


def test_header_features_detect_mismatch_and_brand_spoof():
    h = header_features(PHISH["sender"], PHISH["subject"], PHISH["body"])
    assert h["display_brand_mismatch"] == 1
    assert h["any_ip_url"] == 1 and h["url_sender_mismatch"] == 1 and h["urgent_words"] >= 2
    h2 = header_features(LEGIT["sender"], LEGIT["subject"], LEGIT["body"])
    assert h2["display_brand_mismatch"] == 0 and h2["n_urls"] == 0


# ---------------------------------------------------------------- knowledge base
def test_knowledge_base_integrity():
    kb = json.loads((KB_DIR / "knowledge_base.json").read_text())
    ids = [p["id"] for p in kb["passages"]]
    assert len(ids) == len(set(ids)) >= 30
    for p in kb["passages"]:
        assert p["category"] in kb["categories"], p["id"]
        assert p["url"].startswith("https://") and p["text"] and p["reference"]


# ---------------------------------------------------------------- data preprocessing
@needs_data
def test_splits_and_no_leakage():
    e = pd.read_parquet(PROCESSED / "emails.parquet")
    assert set(e.split) == {"train", "val", "test", "heldout", "external"}
    train = e[e.split == "train"]
    assert not e[e.split != "train"].text.isin(set(train.text)).any(), "duplicate text leaked into evaluation"
    assert not set(train.source) & set(e[e.split == "heldout"].source), "held-out source used in training"
    assert e.text.str.len().min() >= 20 and e.label.isin([0, 1]).all()
    assert e.text.str.len().max() <= 3000


@needs_data
def test_url_labels_flipped_to_one_is_phishing():
    u = pd.read_parquet(PROCESSED / "urls.parquet")
    phi = u[u.source == "PhiUSIIL"]
    # in PhiUSIIL every legitimate URL starts with https://www. -> after flipping they must be label 0
    share_www_legit = phi[phi.label == 0].url.str.startswith("https://www.").mean()
    share_www_phish = phi[phi.label == 1].url.str.startswith("https://www.").mean()
    assert share_www_legit > 0.95 and share_www_phish < 0.2
    assert not u[u.split != "train"].url.isin(set(u[u.split == "train"].url)).any()
    assert set(u.split) == {"train", "val", "test"} and set(u.source) == {"PhiUSIIL", "Hannousse2021"}


# ---------------------------------------------------------------- models and pipeline
@pytest.fixture(scope="module")
def ps():
    if not (MODELS / "fusion_lr.joblib").exists():
        pytest.skip("run train.py first")
    from pipeline import PhishSense
    return PhishSense()


@needs_models
def test_classifier_outputs_valid_probabilities(ps):
    out = ps.classify(**PHISH)
    assert 0 <= out["probability"] <= 1
    assert set(out["branch_scores"]) == {"text_tfidf", "header", "url_max", "has_url"}


@needs_models
def test_obvious_phishing_scores_higher_than_legitimate(ps):
    p, l = ps.analyse(**PHISH), ps.analyse(**LEGIT)
    assert p["label"] == "phishing" and l["label"] == "legitimate"
    assert p["probability"] > l["probability"]


@needs_models
def test_report_cites_only_existing_and_supported_sources(ps):
    out = ps.analyse(**PHISH)
    assert out["evidence"], "phishing verdict should come with evidence"
    for c in out["evidence"]:
        assert c["source_id"] in ps.kb.by_id
        if c["supported"]:
            assert ps.kb.by_id[c["source_id"]]["category"] == c["category"]
            assert f"[{c['source_id']}]" in out["report"]
    assert any(c["supported"] for c in out["evidence"])
    assert {c["category"] for c in out["evidence"]} & {"credential_request", "urgency", "ip_url", "link_domain_mismatch", "link_lure"}


@needs_models
def test_attributions_point_to_real_input_tokens(ps):
    text = clean_text(PHISH["subject"], PHISH["body"])
    phish_cues, _ = ps.cues(PHISH["subject"], PHISH["body"], PHISH["sender"], text)
    tokens = set(re.findall(r"(?u)\b\w\w+\b", text))  # same tokenisation as the TF-IDF vectoriser
    assert any(c["branch"] == "text" for c in phish_cues)
    for c in phish_cues:
        if c["branch"] == "text":
            assert all(w in tokens for w in c["cue"].split())


@needs_models
def test_latency_is_low(ps):
    times = []
    for _ in range(5):
        t = time.perf_counter()
        ps.classify(**PHISH)
        times.append((time.perf_counter() - t) * 1e3)
    assert np.median(times) < 200, f"classification too slow: {np.median(times):.0f} ms"
    assert ps.analyse(**PHISH)["latency_ms"]["total"] < 1500


# ---------------------------------------------------------------- results are produced and sensible
@needs_eval
def test_results_files_and_figures_exist():
    for f in ["metrics.json", "metrics_email.csv", "metrics_url.csv", "results.md", "example_reports.md", "data_summary.json"]:
        assert (OUT / f).exists(), f
    assert len(list(FIG.glob("*.png"))) >= 10


@needs_eval
def test_reported_metrics_meet_minimums():
    m = json.loads((OUT / "metrics.json").read_text())
    fusion_test = [r for r in m["email"] if r["model"] == "PhishSense fusion" and r["set"] == "In-distribution test"][0]
    assert fusion_test["f1"] >= 0.95 and fusion_test["roc_auc"] >= 0.98
    url_rows = [r for r in m["url"] if "Combined (deployed)" in r["model"]]
    assert len(url_rows) == 2 and all(r["roc_auc"] >= 0.85 for r in url_rows)
    f = m["xai_faithfulness"]
    assert f["mean_prob_drop_top_k"][5] > 2 * f["mean_prob_drop_random_k"][5], "explanations not faithful"
    assert m["rag"]["RAG (semantic + category)"]["category_precision@1"] > m["rag"]["Random passage"]["category_precision@1"]


# ---------------------------------------------------------------- Phase 2: DistilRoBERTa
TRANSFORMER_DIR = MODELS / "transformer" / "outputs_transformer" / "run_B" / "model"
needs_transformer = pytest.mark.skipif(not (TRANSFORMER_DIR.exists() and (MODELS / "fusion_transformer.joblib").exists()),
                                       reason="run the GPU training and phase2.py first")


@pytest.fixture(scope="module")
def ps_tr():
    if not (TRANSFORMER_DIR.exists() and (MODELS / "fusion_transformer.joblib").exists()):
        pytest.skip("run the GPU training and phase2.py first")
    from pipeline import PhishSense
    return PhishSense(text_model="distilroberta")


@needs_transformer
def test_transformer_pipeline_separates_phishing_and_legitimate(ps_tr):
    p, l = ps_tr.analyse(**PHISH), ps_tr.analyse(**LEGIT)
    assert p["label"] == "phishing" and l["label"] == "legitimate"
    assert 0 <= l["probability"] < p["probability"] <= 1
    assert "text_distilroberta" in p["branch_scores"]


@needs_transformer
def test_transformer_report_has_supported_citations(ps_tr):
    out = ps_tr.analyse(**PHISH)
    assert any(c["supported"] for c in out["evidence"])
    for c in out["evidence"]:
        assert c["source_id"] in ps_tr.kb.by_id


@needs_transformer
def test_transformer_attribution_refers_to_input_words(ps_tr):
    text = clean_text(PHISH["subject"], PHISH["body"])
    words = {w.strip(".,;:!?\"'()[]{}<>*-_=+/\\|`~").lower() for w in text.split()}
    attrs = ps_tr.transformer.attribution(text, k=10, steps=8)
    assert attrs and all(a["cue"] in words for a in attrs)
    assert any(a["weight"] > 0 for a in attrs)


@needs_transformer
def test_int8_model_agrees_with_full_precision(ps_tr):
    from transformer import DistilRoBERTaBranch
    full = DistilRoBERTaBranch("B", quantize=False)
    texts = [clean_text(PHISH["subject"], PHISH["body"]), clean_text(LEGIT["subject"], LEGIT["body"])]
    assert np.allclose(full.predict_proba(texts)[:, 1], ps_tr.transformer.predict_proba(texts)[:, 1], atol=0.05)


@needs_transformer
def test_transformer_latency_is_acceptable(ps_tr):
    times = []
    for _ in range(5):
        t = time.perf_counter()
        ps_tr.classify(**PHISH)
        times.append((time.perf_counter() - t) * 1e3)
    assert np.median(times) < 300, f"transformer classification too slow: {np.median(times):.0f} ms"


@pytest.mark.skipif(not (OUT / "phase2_results.json").exists(), reason="run phase2.py first")
def test_phase2_results_are_backed_by_outputs():
    m = json.loads((OUT / "phase2_results.json").read_text())
    rows = {(r["set"], r["model"]): r for r in m["metrics"]}
    naz = "Nazario unseen half (phishing only)"
    # phishing-specific training data must raise recall on unseen real phishing
    assert rows[(naz, "DistilRoBERTa Run B (+ Nazario)")]["recall"] > rows[(naz, "DistilRoBERTa Run A (base data)")]["recall"] + 0.2
    assert m["int8_agreement"]["label_agreement_int8_vs_fp32"] >= 0.98
    f = m["transformer_faithfulness"]
    assert f["mean_prob_drop_integrated_gradients"][5] > f["mean_prob_drop_random"][5]
    for name in ["11_text_models_comparison", "12_accuracy_vs_latency", "13_transformer_training_curves", "14_transformer_faithfulness"]:
        assert (FIG / f"{name}.png").exists()
