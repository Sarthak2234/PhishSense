"""Text cleaning plus hand-crafted URL and header/metadata features.

Every feature here is computable from a raw email or raw URL string, so the
same code runs at training time and at inference time.
"""
import html
import math
import re
from collections import Counter
from urllib.parse import urlsplit

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
TAG_RE = re.compile(r"<[^>]+>")
NUM_RE = re.compile(r"\d+")
WS_RE = re.compile(r"\s+")
IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc", "rb.gy",
}
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link", "zip",
    "review", "country", "kim", "loan", "men", "date", "racing", "win", "ru", "cn",
}
FREE_MAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.com",
    "live.com", "msn.com", "yandex.com", "gmx.com", "protonmail.com", "mail.ru",
}
BRANDS = [
    "paypal", "apple", "microsoft", "office365", "outlook", "amazon", "netflix",
    "google", "facebook", "instagram", "whatsapp", "bank", "chase", "wellsfargo",
    "citi", "hsbc", "ebay", "dhl", "fedex", "ups", "irs", "visa", "mastercard",
]
PHISH_WORDS = [
    "login", "signin", "verify", "account", "update", "secure", "banking",
    "confirm", "password", "webscr", "suspend", "unlock", "billing", "wallet",
]
URGENT_WORDS = [
    "urgent", "immediately", "suspended", "verify", "action required", "expire",
    "limited time", "within 24 hours", "final notice", "unusual activity",
    "confirm your", "locked", "winner", "congratulations", "act now",
]
TWO_PART_SUFFIXES = {"co.uk", "com.au", "co.in", "co.jp", "com.br", "org.uk", "ac.uk", "gov.uk", "co.nz"}


def clean_text(subject: str, body: str, max_chars: int = 3000) -> str:
    """Lower-case, strip HTML, and mask URLs/emails/numbers with placeholder tokens."""
    text = f"{subject or ''} \n {body or ''}"
    text = html.unescape(TAG_RE.sub(" ", text))
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = NUM_RE.sub(" numtoken ", text.lower())
    return WS_RE.sub(" ", text).strip()[:max_chars]


def extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:!?") for u in URL_RE.findall(text or "")][:50]


def _host_and_rest(url: str):
    u = url.strip()
    if not re.match(r"^[a-z][a-z0-9+.-]*://", u, re.I):
        u = "http://" + u
    try:
        parts = urlsplit(u)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return "", "", "", None
    return host, parts.path or "", parts.query or "", port


def registered_domain(host: str) -> str:
    labels = [l for l in host.split(".") if l]
    if len(labels) >= 3 and ".".join(labels[-2:]) in TWO_PART_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


URL_FEATURES = [
    "url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_subdomains",
    "n_hyphens_host", "n_digits_host", "digit_ratio", "has_ip", "has_at", "has_port",
    "n_params", "n_special", "host_entropy", "suspicious_tld", "shortener", "punycode",
    "brand_not_in_domain", "phish_words", "path_depth", "double_slash_path", "tld_len",
    "longest_token",
]


def url_features(url: str) -> dict:
    """Lexical features of a URL.

    The scheme and a leading 'www.' are deliberately ignored: in PhiUSIIL every
    legitimate URL starts with 'https://www.', which would otherwise be a
    shortcut that does not transfer to other datasets.
    """
    host, path, query, port = _host_and_rest(url)
    host_nw = host[4:] if host.startswith("www.") else host
    body = host_nw + path + ("?" + query if query else "")
    labels = host_nw.split(".") if host_nw else []
    tld = labels[-1] if labels else ""
    reg = registered_domain(host_nw)
    lower_rest = (host_nw.replace(reg, "") + path + query).lower()
    tokens = re.split(r"[^a-z0-9]+", body.lower())
    return {
        "url_len": len(body),
        "host_len": len(host_nw),
        "path_len": len(path),
        "query_len": len(query),
        "n_dots_host": host_nw.count("."),
        "n_subdomains": max(len(labels) - 2, 0),
        "n_hyphens_host": host_nw.count("-"),
        "n_digits_host": sum(c.isdigit() for c in host_nw),
        "digit_ratio": sum(c.isdigit() for c in body) / max(len(body), 1),
        "has_ip": int(bool(IP_RE.match(host_nw))),
        "has_at": int("@" in url),
        "has_port": int(port is not None),
        "n_params": query.count("&") + (1 if query else 0),
        "n_special": sum(body.count(c) for c in "-_=%~+;$!*,"),
        "host_entropy": _entropy(host_nw),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "shortener": int(reg in SHORTENERS),
        "punycode": int("xn--" in host_nw),
        "brand_not_in_domain": int(any(b in lower_rest for b in BRANDS) and not any(b in reg for b in BRANDS)),
        "phish_words": sum(w in body.lower() for w in PHISH_WORDS),
        "path_depth": path.count("/"),
        "double_slash_path": int("//" in path),
        "tld_len": len(tld),
        "longest_token": max((len(t) for t in tokens), default=0),
    }


HEADER_FEATURES = [
    "has_sender", "sender_free_mail", "sender_digits", "display_brand_mismatch",
    "n_urls", "n_url_domains", "url_sender_mismatch", "any_ip_url", "any_shortener",
    "has_html", "subj_exclaim", "subj_upper_ratio", "urgent_words", "money_mentions",
    "body_len_log",
]


def parse_sender(sender: str):
    sender = sender or ""
    m = re.search(r"<([^>]+)>", sender)
    addr = (m.group(1) if m else sender).strip().lower()
    display = sender[: m.start()].strip(' "').lower() if m else ""
    domain = addr.split("@")[-1] if "@" in addr else ""
    return display, addr, domain


def header_features(sender: str, subject: str, body: str) -> dict:
    """Sender/metadata and structural features of an email."""
    display, addr, sdomain = parse_sender(sender)
    sreg = registered_domain(sdomain) if sdomain else ""
    urls = extract_urls(body)
    hosts = [_host_and_rest(u)[0] for u in urls]
    regs = {registered_domain(h[4:] if h.startswith("www.") else h) for h in hosts if h}
    subject = subject or ""
    text_l = f"{subject} {body or ''}".lower()
    letters = [c for c in subject if c.isalpha()]
    return {
        "has_sender": int(bool(addr)),
        "sender_free_mail": int(sreg in FREE_MAIL),
        "sender_digits": sum(c.isdigit() for c in addr.split("@")[0]) if addr else 0,
        "display_brand_mismatch": int(any(b in display for b in BRANDS) and not any(b in sreg for b in BRANDS)),
        "n_urls": len(urls),
        "n_url_domains": len(regs),
        "url_sender_mismatch": int(bool(sreg) and bool(regs) and sreg not in regs),
        "any_ip_url": int(any(IP_RE.match(h) for h in hosts)),
        "any_shortener": int(bool(regs & SHORTENERS)),
        "has_html": int(bool(re.search(r"<\s*(html|a\s+href|table|div)", body or "", re.I))),
        "subj_exclaim": subject.count("!"),
        "subj_upper_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
        "urgent_words": sum(w in text_l for w in URGENT_WORDS),
        "money_mentions": len(re.findall(r"[$€£]\s?\d|\bmoney\b|\bprize\b|\bmillion\b|\bpayment\b", text_l)),
        "body_len_log": math.log1p(len(body or "")),
    }
