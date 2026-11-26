# PhishSense - results summary

All numbers are produced by `src/evaluate.py` on the splits described in `data_summary.json`.

## Email classification

| set                  | model                              |    n |   accuracy |   precision |   recall |     f1 |    fpr |   roc_auc |
|:---------------------|:-----------------------------------|-----:|-----------:|------------:|---------:|-------:|-------:|----------:|
| In-distribution test | TF-IDF + NaiveBayes (baseline)     | 3427 |     0.9662 |      0.9822 |   0.9408 | 0.961  | 0.0136 |    0.9958 |
| In-distribution test | TF-IDF + LogReg (text branch)      | 3427 |     0.9866 |      0.9862 |   0.9836 | 0.9849 | 0.011  |    0.9989 |
| In-distribution test | Header XGBoost (header branch)     | 3427 |     0.8089 |      0.8657 |   0.6739 | 0.7579 | 0.0834 |    0.9012 |
| In-distribution test | URL XGBoost max-score (URL branch) | 3427 |     0.5016 |      0.2596 |   0.0664 | 0.1058 | 0.1511 |    0.5183 |
| In-distribution test | PhishSense fusion                  | 3427 |     0.9869 |      0.9805 |   0.9901 | 0.9853 | 0.0157 |    0.999  |
| In-distribution test | MiniLM embeddings + LogReg         | 3427 |     0.953  |      0.9491 |   0.9448 | 0.947  | 0.0404 |    0.9912 |
| Held-out sources     | TF-IDF + NaiveBayes (baseline)     | 9895 |     0.7991 |      0.9365 |   0.7075 | 0.8061 | 0.0691 |    0.9224 |
| Held-out sources     | TF-IDF + LogReg (text branch)      | 9895 |     0.8941 |      0.9559 |   0.8603 | 0.9056 | 0.0572 |    0.9622 |
| Held-out sources     | Header XGBoost (header branch)     | 9895 |     0.4614 |      0.633  |   0.2082 | 0.3134 | 0.1739 |    0.6688 |
| Held-out sources     | URL XGBoost max-score (URL branch) | 9895 |     0.3426 |      0.4063 |   0.2467 | 0.307  | 0.5194 |    0.2679 |
| Held-out sources     | PhishSense fusion                  | 9895 |     0.8795 |      0.9474 |   0.8426 | 0.892  | 0.0673 |    0.9606 |
| Held-out sources     | MiniLM embeddings + LogReg         | 9895 |     0.8523 |      0.885  |   0.8618 | 0.8733 | 0.1613 |    0.9303 |
| External corpus      | TF-IDF + NaiveBayes (baseline)     | 5117 |     0.9119 |      0.8209 |   0.8082 | 0.8145 | 0.0555 |    0.9606 |
| External corpus      | TF-IDF + LogReg (text branch)      | 5117 |     0.9386 |      0.8362 |   0.9249 | 0.8783 | 0.057  |    0.9822 |
| External corpus      | Header XGBoost (header branch)     | 5117 |     0.7672 |      0.5323 |   0.2286 | 0.3198 | 0.0632 |    0.7326 |
| External corpus      | URL XGBoost max-score (URL branch) | 5117 |     0.4788 |      0.1914 |   0.3649 | 0.2511 | 0.4854 |    0.3711 |
| External corpus      | PhishSense fusion                  | 5117 |     0.9416 |      0.8663 |   0.8939 | 0.8799 | 0.0434 |    0.9763 |
| External corpus      | MiniLM embeddings + LogReg         | 5117 |     0.8695 |      0.6729 |   0.8849 | 0.7645 | 0.1354 |    0.9526 |


## Fusion recall / FPR per unseen source

|                        |    n |   phishing_share |   recall |      fpr |
|:-----------------------|-----:|-----------------:|---------:|---------:|
| Nazario                | 1510 |           1      |   0.5768 | nan      |
| Nigerian_Fraud         | 3081 |           1      |   0.9698 | nan      |
| SpamAssasin            | 5304 |           0.2355 |   0.8503 |   0.0673 |
| Phishing_Email(Kaggle) | 5117 |           0.2394 |   0.8939 |   0.0434 |


## URL classification (cross-dataset)

| set                | model                                      |    n |   accuracy |   precision |   recall |     f1 |    fpr |   roc_auc |
|:-------------------|:-------------------------------------------|-----:|-----------:|------------:|---------:|-------:|-------:|----------:|
| PhiUSIIL test      | URL XGBoost trained on Combined (deployed) | 9000 |     0.876  |      0.9435 |   0.7526 | 0.8373 | 0.0332 |    0.9035 |
| PhiUSIIL test      | URL XGBoost trained on PhiUSIIL only       | 9000 |     0.8843 |      0.9443 |   0.7727 | 0.8499 | 0.0336 |    0.905  |
| PhiUSIIL test      | URL XGBoost trained on Hannousse2021 only  | 9000 |     0.8148 |      0.9509 |   0.5937 | 0.731  | 0.0226 |    0.8415 |
| PhiUSIIL test      | URL LogReg trained on Combined (baseline)  | 9000 |     0.8593 |      0.9492 |   0.7059 | 0.8097 | 0.0278 |    0.8803 |
| Hannousse2021 test | URL XGBoost trained on Combined (deployed) | 3769 |     0.8432 |      0.7811 |   0.9533 | 0.8586 | 0.2667 |    0.9451 |
| Hannousse2021 test | URL XGBoost trained on PhiUSIIL only       | 3769 |     0.5158 |      0.5079 |   0.9936 | 0.6722 | 0.9613 |    0.6666 |
| Hannousse2021 test | URL XGBoost trained on Hannousse2021 only  | 3769 |     0.8748 |      0.8723 |   0.8779 | 0.8751 | 0.1283 |    0.9491 |
| Hannousse2021 test | URL LogReg trained on Combined (baseline)  | 3769 |     0.7586 |      0.6967 |   0.915  | 0.7911 | 0.3977 |    0.8747 |


## Data experiment: adding phishing-specific emails (text branch)

|                        |   nazario_holdout_recall |   spamassassin_f1 |   in_distribution_f1 |
|:-----------------------|-------------------------:|------------------:|---------------------:|
| train sources only     |                   0.5616 |            0.8733 |               0.9849 |
| + 50% Nazario phishing |                   0.9854 |            0.874  |               0.9827 |


## Explainability

- Deletion test on 300 correctly flagged phishing emails: removing the top-5 attributed words lowers P(phishing) by 0.139 on average, versus 0.009 for 5 random words.
- LIME agreement: 0.95 of LIME's top positive words are in our top-10 attributed words (30 emails).

## RAG evidence

|                              |   claims |   category_precision@1 |   claim_support_rate |   unsupported_claims_flagged |   claims_needing_refinement |   reports_with_>=1_citation |   avg_claims_per_report |
|:-----------------------------|---------:|-----------------------:|---------------------:|-----------------------------:|----------------------------:|----------------------------:|------------------------:|
| RAG (semantic + category)    |      767 |                 1      |               0.9544 |                          nan |                         nan |                      nan    |                nan      |
| RAG (semantic only)          |      767 |                 0.837  |               0.7914 |                          nan |                         nan |                      nan    |                nan      |
| Random passage               |      767 |                 0.0704 |               0.0678 |                          nan |                         nan |                      nan    |                nan      |
| RAG + evidence check (final) |      767 |               nan      |               0.9544 |                           35 |                          35 |                        0.97 |                  2.5567 |


## Latency (CPU, single email)

|          |   p50_ms |   p95_ms |   mean_ms |
|:---------|---------:|---------:|----------:|
| classify |     11.4 |     20.9 |      12   |
| explain  |     18.2 |     39   |      18.7 |
| rag      |      0   |     65.2 |      16.9 |
| total    |     37.8 |    111.9 |      47.7 |


Batch classification throughput: 2688 emails/s.
