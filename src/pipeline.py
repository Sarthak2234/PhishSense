"""End-to-end PhishSense inference: classify -> attribute -> retrieve -> cited report.

Usage:
    python pipeline.py --subject "..." --sender "..." --body "..."
"""
import argparse
import json
import time

import joblib
import numpy as np

from branches import email_url_scores, ensemble_matrix, fusion_matrix, header_frame, url_frame
from config import MAX_CHARS, MODELS
from explain import header_attribution, text_attribution, url_attribution
from features import clean_text, extract_urls
from rag import KnowledgeBase, explain_with_evidence

# text_model -> (TF-IDF checkpoint or None, uses DistilRoBERTa, fusion checkpoint)
TEXT_MODELS = {
    "tfidf": ("text_tfidf_lr.joblib", False, "fusion_lr.joblib"),             # Fusion v1 (Phase 1)
    "distilroberta": (None, True, "fusion_transformer.joblib"),               # Fusion v2
    "ensemble": ("text_tfidf_lr_B.joblib", True, "fusion_ensemble.joblib"),   # Fusion v3
}


class PhishSense:
    def __init__(self, with_rag=True, text_model="tfidf"):
        tfidf_file, use_transformer, fusion_file = TEXT_MODELS[text_model]
        self.text_model_name = text_model
        self.text_model = joblib.load(MODELS / tfidf_file) if tfidf_file else None
        self.transformer = None
        if use_transformer:
            from transformer import DistilRoBERTaBranch
            self.transformer = DistilRoBERTaBranch(joblib.load(MODELS / fusion_file).get("run", "B"))
        self.url_model = joblib.load(MODELS / "url_xgb.joblib")
        self.header_model = joblib.load(MODELS / "header_xgb.joblib")
        fusion = joblib.load(MODELS / fusion_file)
        self.fusion, self.threshold = fusion["model"], fusion["threshold"]
        self.kb = KnowledgeBase() if with_rag else None
        self.analyse("warm up", "warm up the models http://example.com", "a@b.com")  # first call pays load costs

    def classify(self, subject="", body="", sender=""):
        text = clean_text(subject, body, MAX_CHARS)
        p_head = self.header_model.predict_proba(header_frame([sender], [subject], [body]))[:, 1]
        p_url, has_url = email_url_scores(self.url_model, [body])
        scores = {}
        if self.text_model is not None:
            scores["tfidf"] = self.text_model.predict_proba([text])[:, 1]
        if self.transformer is not None:
            scores["distilroberta"] = self.transformer.predict_proba([text])[:, 1]
        if self.text_model_name == "ensemble":
            X = ensemble_matrix(scores["tfidf"], scores["distilroberta"], p_head, p_url, has_url)
        else:
            X = fusion_matrix(next(iter(scores.values())), p_head, p_url, has_url)
        p = float(self.fusion.predict_proba(X)[0, 1])
        branch_contrib = dict(zip(X.columns, (self.fusion.coef_[0] * X.values[0]).round(3).tolist()))
        return {
            "label": "phishing" if p >= self.threshold else "legitimate",
            "probability": round(p, 4), "threshold": round(self.threshold, 2), "text_model": self.text_model_name,
            "branch_scores": {**{f"text_{k}": round(float(v[0]), 4) for k, v in scores.items()},
                              "header": round(float(p_head[0]), 4),
                              "url_max": round(float(p_url[0]), 4), "has_url": int(has_url[0])},
            "fusion_contributions": branch_contrib, "_text": text,
        }

    def cues(self, subject, body, sender, text):
        """Top cues per branch. Text attributions (TF-IDF coef*value or DistilRoBERTa Integrated
        Gradients) and tree SHAP values are on different scales, so each branch is ranked separately.

        The ensemble explains its text evidence with the exact TF-IDF attribution (milliseconds);
        the transformer's share of the decision is shown by the fusion contributions. The
        DistilRoBERTa-only model uses Integrated Gradients (about a second or more on CPU)."""
        if self.text_model_name == "distilroberta":
            text_cues = self.transformer.attribution(text, k=15, steps=8)
        else:
            text_cues = text_attribution(self.text_model, text, k=15)
        struct = header_attribution(self.header_model, sender, subject, body, k=4)
        urls = extract_urls(body)
        if urls:  # explain the riskiest URL only
            scores = self.url_model.predict_proba(url_frame(urls[:20]))[:, 1]
            struct += url_attribution(self.url_model, urls[int(np.argmax(scores))], k=3)
        phish = [c for c in text_cues if c["weight"] > 0][:4]
        phish += sorted([c for c in struct if c["weight"] > 0], key=lambda c: -c["weight"])[:4]
        legit = sorted([c for c in text_cues + struct if c["weight"] < 0], key=lambda c: c["weight"])[:3]
        return phish, legit

    def analyse(self, subject="", body="", sender=""):
        t0 = time.perf_counter()
        result = self.classify(subject, body, sender)
        t1 = time.perf_counter()
        phish_cues, legit_cues = self.cues(subject, body, sender, result.pop("_text"))
        t2 = time.perf_counter()
        claims = []
        if self.kb is not None and result["label"] == "phishing":
            claims = explain_with_evidence(self.kb, phish_cues)
        t3 = time.perf_counter()
        result.update({
            "indicators": phish_cues, "counter_indicators": legit_cues, "evidence": claims,
            "report": self.report(result, phish_cues, legit_cues, claims),
            "latency_ms": {"classify": round((t1 - t0) * 1e3, 1), "explain": round((t2 - t1) * 1e3, 1),
                           "rag": round((t3 - t2) * 1e3, 1), "total": round((t3 - t0) * 1e3, 1)},
        })
        return result

    @staticmethod
    def report(result, phish_cues, legit_cues, claims):
        lines = [f"Verdict: {result['label'].upper()} (P(phishing) = {result['probability']:.2f}, threshold {result['threshold']:.2f})."]
        if result["label"] == "phishing":
            for c in claims:
                tag = f"[{c['source_id']}]" if c["supported"] else "[unsupported]"
                lines.append(f"- {c['sentence']} {tag}")
            sources = {c["source_id"]: c for c in claims if c["supported"]}
            if sources:
                lines.append("Sources: " + "; ".join(f"[{i}] {c['source']} - {c['url']}" for i, c in sources.items()))
            lines.append("Advice: do not click links or reply; verify with the organisation through a known channel [KB32].")
        else:
            lines.append("No strong phishing indicators outweighed the legitimate signals.")
            if legit_cues:
                lines.append("Main signals towards legitimate: " + ", ".join(f"'{c['cue']}'" for c in legit_cues) + ".")
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="")
    ap.add_argument("--sender", default="")
    ap.add_argument("--body", required=True)
    ap.add_argument("--text-model", choices=list(TEXT_MODELS), default="tfidf")
    a = ap.parse_args()
    out = PhishSense(text_model=a.text_model).analyse(a.subject, a.body, a.sender)
    print(out["report"])
    print(json.dumps({k: out[k] for k in ("branch_scores", "fusion_contributions", "latency_ms")}, indent=2))


if __name__ == "__main__":
    main()
