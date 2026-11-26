# Data

Datasets are not stored in this repository (size/licensing). Download them and place the CSV files in `data/raw/`:

| File | Source |
|---|---|
| CEAS_08.csv, Enron.csv, Ling.csv, Nazario.csv, Nigerian_Fraud.csv, SpamAssasin.csv, phishing_email.csv | Public phishing/spam email corpora (Kaggle "Phishing Email Dataset") |
| Phishing_Email.csv | Independent Kaggle email corpus, used as the external test set |
| PhiUSIIL_Phishing_URL_Dataset.csv | PhiUSIIL Phishing URL dataset (UCI) |

Then run `./run_all.sh`; `src/preprocess.py` writes the cleaned splits to `data/processed/`.
