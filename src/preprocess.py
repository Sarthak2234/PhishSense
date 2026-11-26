"""Load, clean, deduplicate, sample and split all datasets.

Outputs (data/processed/):
  emails.parquet  one row per email with split in {train,val,test,heldout,external}
  urls.parquet    one row per URL with split in {train,val,test,external}
  data_summary.json
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (EMAIL_CAPS, EXTERNAL_EMAIL_CAP, HELDOUT_SOURCES, MAX_CHARS,
                    OUT, PROCESSED, PROJECT, RAW, SEED, TRAIN_SOURCES, URL_CAP)
from features import clean_text

NORM_RE = re.compile(r"[^a-z]+")


def _dedup_key(clean: str) -> str:
    """Near-duplicate key: letters only, first 400 chars (catches template copies
    that differ only in numbers, URLs, names' punctuation or whitespace)."""
    return hashlib.md5(NORM_RE.sub("", clean)[:400].encode()).hexdigest()


def load_emails() -> pd.DataFrame:
    frames = []
    for src, cap in EMAIL_CAPS.items():
        df = pd.read_csv(RAW / f"{src}.csv", on_bad_lines="skip", engine="python")
        for col in ("sender", "subject", "body"):
            if col not in df:
                df[col] = ""
        df = df[["sender", "subject", "body", "label"]].copy()
        df["source"] = src
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label", "body"])
    df["label"] = df["label"].astype(int)
    return df.fillna("")


def load_external_emails() -> pd.DataFrame:
    df = pd.read_csv(PROJECT / "Phishing_Email.csv")
    df = df.rename(columns={"Email Text": "body", "Email Type": "type"}).dropna(subset=["body"])
    df["label"] = (df["type"] == "Phishing Email").astype(int)
    df["sender"], df["subject"], df["source"] = "", "", "Phishing_Email(Kaggle)"
    return df[["sender", "subject", "body", "label", "source"]]


def build_emails(stats: dict) -> pd.DataFrame:
    df = load_emails()
    ext = load_external_emails()
    stats["email_raw_rows"] = {**df.source.value_counts().to_dict(), "Phishing_Email(Kaggle)": len(ext)}

    df = pd.concat([df, ext], ignore_index=True)
    df["body"] = df["body"].astype(str)
    df["text"] = [clean_text(s, b, MAX_CHARS) for s, b in zip(df.subject, df.body)]
    df = df[df.text.str.len() >= 20]
    df["dkey"] = df.text.map(_dedup_key)

    # Drop duplicates inside the corpus and conflicting-label duplicates.
    before = len(df)
    conflict = df.groupby("dkey").label.nunique()
    df = df[~df.dkey.isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("dkey")
    stats["email_duplicates_removed"] = int(before - len(df))

    rng = np.random.RandomState(SEED)
    parts = []
    for src, g in df.groupby("source"):
        cap = EMAIL_CAPS.get(src, EXTERNAL_EMAIL_CAP)
        if cap and len(g) > cap:
            g = g.sample(cap, random_state=rng)
        parts.append(g)
    df = pd.concat(parts)

    pool = df[df.source.isin(TRAIN_SOURCES)]
    train, rest = train_test_split(pool, test_size=0.30, stratify=pool.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    df["split"] = "external"
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"
    df.loc[df.source.isin(HELDOUT_SOURCES), "split"] = "heldout"
    return df.drop(columns=["dkey"]).reset_index(drop=True)


def load_urls(stats: dict) -> pd.DataFrame:
    phi = pd.read_csv(RAW / "PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"], encoding="utf-8-sig")
    # PhiUSIIL convention: label 1 = legitimate, 0 = phishing -> flip to 1 = phishing.
    phi = pd.DataFrame({"url": phi.URL, "label": 1 - phi.label, "source": "PhiUSIIL"})
    phi = phi.drop_duplicates("url").sample(min(URL_CAP, len(phi)), random_state=SEED)
    train, rest = train_test_split(phi, test_size=0.30, stratify=phi.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    phi["split"] = "train"
    phi.loc[val.index, "split"] = "val"
    phi.loc[test.index, "split"] = "test"

    # Hannousse (2021) ships its own Training/Testing files; 15% of Training becomes validation.
    # PhiUSIIL's legitimate URLs are all bare homepages (no path), so a URL model trained on
    # PhiUSIIL alone learns "has a path = phishing". Training on both fixes this; evaluate.py
    # reports the single-source cross-dataset results as the generalisation experiment.
    parts = []
    for f, split in (("Training.csv", "train"), ("Testing.csv", "test")):
        h = pd.read_csv(RAW / "Phishing URL" / f)
        parts.append(pd.DataFrame({"url": h.url, "label": (h[h.columns[-1]] == "phishing").astype(int),
                                   "source": "Hannousse2021", "split": split}))
    han = pd.concat(parts, ignore_index=True).drop_duplicates("url")
    han = han[~han.url.isin(phi.url)]
    han_tr = han[han.split == "train"]
    _, han_val = train_test_split(han_tr, test_size=0.15, stratify=han_tr.label, random_state=SEED)
    han.loc[han_val.index, "split"] = "val"
    stats["url_rows"] = {"PhiUSIIL_sampled": len(phi), "Hannousse2021": len(han)}
    path_share = lambda s: float(s.map(lambda u: len(u.split("://", 1)[-1].split("/", 1)[-1].strip("/")) > 0
                                       if "/" in u.split("://", 1)[-1] else False).mean())
    stats["url_share_with_path"] = {f"{n}_{'phish' if l else 'legit'}": path_share(d[d.label == l].url)
                                    for n, d in (("PhiUSIIL", phi), ("Hannousse2021", han)) for l in (0, 1)}
    return pd.concat([phi, han], ignore_index=True)


def main():
    stats = {}
    emails = build_emails(stats)
    urls = load_urls(stats)

    # Leakage checks: no identical cleaned text shared between training and any evaluation split.
    train_keys = set(emails.loc[emails.split == "train", "text"])
    stats["email_text_overlap_train_vs_eval"] = int(emails[emails.split != "train"].text.isin(train_keys).sum())
    stats["url_overlap_train_vs_eval"] = int(urls[urls.split != "train"].url.isin(set(urls.loc[urls.split == "train", "url"])).sum())
    stats["email_split_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in emails.groupby(["split", "label"]).size().items()}
    stats["email_source_split"] = {f"{k[0]}|{k[1]}": int(v) for k, v in emails.groupby(["source", "split"]).size().items()}
    stats["url_split_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in urls.groupby(["split", "label"]).size().items()}

    emails.to_parquet(PROCESSED / "emails.parquet", index=False)
    urls.to_parquet(PROCESSED / "urls.parquet", index=False)
    (OUT / "data_summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
