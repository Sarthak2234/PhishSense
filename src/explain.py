"""Local attribution for each branch and mapping of cues to indicator categories.

* Text branch (TF-IDF + logistic regression): contribution of a term = coef * tfidf
  value. For a linear model this equals Linear SHAP with a zero baseline, so it is
  exact and costs microseconds (LIME is used only as an agreement check in evaluation).
* URL and header branches (XGBoost): TreeSHAP values via `pred_contribs=True`.
"""
import numpy as np
import xgboost as xgb

from branches import header_frame, url_frame
from features import HEADER_FEATURES, URL_FEATURES

# keyword stem -> indicator category (used for text cues)
TEXT_CUE_MAP = {
    "urgency": ["urgent", "immediate", "suspend", "expire", "deadline", "within", "final", "notice", "alert", "limited", "now", "warning"],
    "credential_request": ["verify", "password", "login", "log in", "sign in", "signin", "account", "confirm", "update", "credential", "security", "unlock", "validate", "identity"],
    "brand_impersonation": ["paypal", "ebay", "bank", "apple", "microsoft", "amazon", "netflix", "wells", "chase", "citibank", "barclays", "hsbc"],
    "advance_fee": ["million", "fund", "transfer", "beneficiary", "inheritance", "barrister", "next of kin", "deceased", "foreign", "diplomat", "consignment", "nigeria", "dollars", "usd"],
    "prize": ["won", "winner", "prize", "lottery", "claim", "congratulation", "award", "sweepstake"],
    "payment_bec": ["invoice", "payment", "wire", "remit", "gift card", "billing", "refund"],
    "attachment": ["attach", "document", "pdf", "open the file", "download"],
    "generic_greeting": ["dear customer", "dear user", "dear member", "dear sir", "valued customer", "dear friend"],
    "link_lure": ["click", "urltoken", "link", "here", "visit", "follow"],
    "spam_marketing": ["viagra", "pills", "meds", "pharmacy", "discount", "offer", "price", "cheap", "save", "loan", "mortgage", "software", "oem", "rolex", "replica", "stock"],
}

URL_CUE_MAP = {
    "has_ip": "ip_url", "shortener": "url_shortener", "punycode": "lookalike_domain",
    "brand_not_in_domain": "lookalike_domain", "suspicious_tld": "suspicious_tld",
    "n_hyphens_host": "lookalike_domain", "has_at": "obfuscated_url", "n_subdomains": "obfuscated_url",
    "url_len": "obfuscated_url", "path_len": "obfuscated_url", "query_len": "obfuscated_url",
    "n_params": "obfuscated_url", "n_special": "obfuscated_url", "double_slash_path": "obfuscated_url",
    "host_entropy": "lookalike_domain", "n_digits_host": "lookalike_domain", "digit_ratio": "obfuscated_url",
    "phish_words": "credential_request", "longest_token": "obfuscated_url",
}

HEADER_CUE_MAP = {
    "sender_free_mail": "sender_anomaly", "sender_digits": "sender_anomaly", "has_sender": "sender_anomaly",
    "display_brand_mismatch": "brand_impersonation", "url_sender_mismatch": "link_domain_mismatch",
    "any_ip_url": "ip_url", "any_shortener": "url_shortener", "has_html": "html_content",
    "subj_exclaim": "urgency", "subj_upper_ratio": "urgency", "urgent_words": "urgency",
    "money_mentions": "advance_fee", "n_urls": "link_lure", "n_url_domains": "link_domain_mismatch",
}

# human-readable wording for structured cues
FEATURE_TEXT = {
    "sender_free_mail": "sender uses a free webmail domain", "sender_digits": "digits in the sender's local part",
    "display_brand_mismatch": "display name mentions a brand the sender domain does not match",
    "url_sender_mismatch": "links point to a domain different from the sender",
    "any_ip_url": "a link uses a raw IP address", "any_shortener": "a shortened link is present",
    "has_html": "HTML-formatted body", "subj_exclaim": "exclamation marks in the subject",
    "subj_upper_ratio": "subject written largely in capitals", "urgent_words": "urgency phrases",
    "money_mentions": "mentions of money or prizes", "n_urls": "number of links",
    "n_url_domains": "links to several different domains", "has_sender": "sender header presence",
    "body_len_log": "message length",
    "has_ip": "host is a raw IP address", "shortener": "URL shortener", "punycode": "punycode (xn--) domain",
    "brand_not_in_domain": "brand name outside the registered domain", "suspicious_tld": "abused top-level domain",
    "n_hyphens_host": "hyphens in the host name", "has_at": "'@' symbol in the URL",
    "n_subdomains": "many subdomains", "url_len": "long URL", "path_len": "long path", "query_len": "long query string",
    "n_params": "many query parameters", "n_special": "many special characters", "double_slash_path": "'//' inside the path",
    "host_entropy": "random-looking host name", "n_digits_host": "digits in the host name", "digit_ratio": "high digit ratio",
    "phish_words": "login/verify-style words in the URL", "longest_token": "very long token in the URL",
    "tld_len": "top-level domain length", "n_dots_host": "dots in the host name", "host_len": "long host name",
    "has_port": "explicit port in the URL",
}


def text_category(term: str) -> str:
    for cat, stems in TEXT_CUE_MAP.items():
        if any(s in term for s in stems):
            return cat
    return "general"


def text_attribution(text_model, text: str, k: int = 8):
    """Top terms pushing the text branch towards (+) or away from (-) phishing."""
    vec, lr = text_model.named_steps["tfidfvectorizer"], text_model.named_steps["logisticregression"]
    x = vec.transform([text])
    idx = x.indices
    contrib = x.data * lr.coef_[0][idx]
    if not hasattr(vec, "_names_cache"):
        vec._names_cache = vec.get_feature_names_out()
    names = vec._names_cache
    order = np.argsort(-np.abs(contrib))[:k]
    return [{"branch": "text", "cue": names[idx[i]], "weight": float(contrib[i]),
             "category": text_category(names[idx[i]])} for i in order]


def tree_attribution(model, frame, feature_names, cue_map, branch, k=5):
    contribs = model.get_booster().predict(xgb.DMatrix(frame), pred_contribs=True)[0][:-1]
    order = np.argsort(-np.abs(contribs))[:k]
    out = []
    for i in order:
        name = feature_names[i]
        out.append({"branch": branch, "cue": FEATURE_TEXT.get(name, name), "feature": name,
                    "value": float(frame.iloc[0, i]), "weight": float(contribs[i]),
                    "category": cue_map.get(name, "general")})
    return out


def header_attribution(header_model, sender, subject, body, k=5):
    return tree_attribution(header_model, header_frame([sender], [subject], [body]),
                            HEADER_FEATURES, HEADER_CUE_MAP, "header", k)


def url_attribution(url_model, url, k=4):
    out = tree_attribution(url_model, url_frame([url]), URL_FEATURES, URL_CUE_MAP, "url", k)
    for c in out:
        c["url"] = url
    return out
