"""Central paths and experiment settings for PhishSense."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROJECT = RAW  # external Phishing_Email.csv is expected in data/raw/
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
KB_DIR = ROOT / "kb"
OUT = ROOT / "results"
FIG = OUT / "figures"

SEED = 42

# Sampling caps per source (keeps the whole pipeline to minutes on CPU).
EMAIL_CAPS = {
    "CEAS_08": 10000,
    "Enron": 10000,
    "Ling": None,          # all 2,859
    "SpamAssasin": None,   # all 5,809
    "Nazario": None,       # all 1,565
    "Nigerian_Fraud": None,  # all 3,332
}
EXTERNAL_EMAIL_CAP = 6000   # Phishing_Email.csv (independent Kaggle corpus)
URL_CAP = 60000             # PhiUSIIL sample

# Evaluation protocol
TRAIN_SOURCES = ["CEAS_08", "Enron", "Ling"]               # 70/15/15 split
HELDOUT_SOURCES = ["SpamAssasin", "Nazario", "Nigerian_Fraud"]  # never seen in training

MAX_CHARS = 3000          # truncate long bodies (speed, latency)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

for d in (PROCESSED, MODELS, OUT, FIG):
    d.mkdir(parents=True, exist_ok=True)
