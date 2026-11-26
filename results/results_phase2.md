# PhishSense Phase 2 - DistilRoBERTa results

Produced by `src/phase2.py`. Every model is scored on identical email sets.

## Classification

| set                                 | model                                                 |    n |   accuracy |   precision |   recall |     f1 |    fpr |   roc_auc |
|:------------------------------------|:------------------------------------------------------|-----:|-----------:|------------:|---------:|-------:|-------:|----------:|
| In-distribution test                | TF-IDF + LR (base data)                               | 3427 |     0.9866 |      0.9862 |   0.9836 | 0.9849 | 0.011  |    0.9989 |
| In-distribution test                | TF-IDF + LR (+ Nazario)                               | 3427 |     0.9848 |      0.9791 |   0.9869 | 0.983  | 0.0168 |    0.9989 |
| In-distribution test                | DistilRoBERTa Run A (base data)                       | 3427 |     0.9927 |      0.9915 |   0.9921 | 0.9918 | 0.0068 |    0.9995 |
| In-distribution test                | DistilRoBERTa Run B (+ Nazario)                       | 3427 |     0.9912 |      0.994  |   0.9862 | 0.9901 | 0.0047 |    0.9991 |
| In-distribution test                | Fusion v1 (TF-IDF base + header + URL)                | 3427 |     0.9869 |      0.9805 |   0.9901 | 0.9853 | 0.0157 |    0.999  |
| In-distribution test                | Fusion v2 (DistilRoBERTa B + header + URL)            | 3427 |     0.9912 |      0.9863 |   0.9941 | 0.9902 | 0.011  |    0.9982 |
| In-distribution test                | Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL) | 3427 |     0.9918 |      0.9863 |   0.9954 | 0.9908 | 0.011  |    0.9997 |
| SpamAssassin + Nigerian (unseen)    | TF-IDF + LR (base data)                               | 8385 |     0.9537 |      0.9473 |   0.964  | 0.9556 | 0.0572 |    0.9893 |
| SpamAssassin + Nigerian (unseen)    | TF-IDF + LR (+ Nazario)                               | 8385 |     0.9583 |      0.9444 |   0.9767 | 0.9603 | 0.0614 |    0.992  |
| SpamAssassin + Nigerian (unseen)    | DistilRoBERTa Run A (base data)                       | 8385 |     0.9106 |      0.9738 |   0.8497 | 0.9075 | 0.0244 |    0.9801 |
| SpamAssassin + Nigerian (unseen)    | DistilRoBERTa Run B (+ Nazario)                       | 8385 |     0.9314 |      0.9686 |   0.8963 | 0.931  | 0.0311 |    0.9846 |
| SpamAssassin + Nigerian (unseen)    | Fusion v1 (TF-IDF base + header + URL)                | 8385 |     0.934  |      0.9368 |   0.9353 | 0.9361 | 0.0673 |    0.982  |
| SpamAssassin + Nigerian (unseen)    | Fusion v2 (DistilRoBERTa B + header + URL)            | 8385 |     0.9377 |      0.9518 |   0.9263 | 0.9389 | 0.0501 |    0.9712 |
| SpamAssassin + Nigerian (unseen)    | Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL) | 8385 |     0.9604 |      0.9612 |   0.9621 | 0.9617 | 0.0414 |    0.9915 |
| Nazario unseen half (phishing only) | TF-IDF + LR (base data)                               |  750 |     0.576  |      1      |   0.576  | 0.731  | 0      |  nan      |
| Nazario unseen half (phishing only) | TF-IDF + LR (+ Nazario)                               |  750 |     0.98   |      1      |   0.98   | 0.9899 | 0      |  nan      |
| Nazario unseen half (phishing only) | DistilRoBERTa Run A (base data)                       |  750 |     0.28   |      1      |   0.28   | 0.4375 | 0      |  nan      |
| Nazario unseen half (phishing only) | DistilRoBERTa Run B (+ Nazario)                       |  750 |     0.9627 |      1      |   0.9627 | 0.981  | 0      |  nan      |
| Nazario unseen half (phishing only) | Fusion v1 (TF-IDF base + header + URL)                |  750 |     0.5867 |      1      |   0.5867 | 0.7395 | 0      |  nan      |
| Nazario unseen half (phishing only) | Fusion v2 (DistilRoBERTa B + header + URL)            |  750 |     0.976  |      1      |   0.976  | 0.9879 | 0      |  nan      |
| Nazario unseen half (phishing only) | Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL) |  750 |     0.9893 |      1      |   0.9893 | 0.9946 | 0      |  nan      |
| External Kaggle corpus              | TF-IDF + LR (base data)                               | 5117 |     0.9386 |      0.8362 |   0.9249 | 0.8783 | 0.057  |    0.9822 |
| External Kaggle corpus              | TF-IDF + LR (+ Nazario)                               | 5117 |     0.94   |      0.8297 |   0.9429 | 0.8827 | 0.0609 |    0.9865 |
| External Kaggle corpus              | DistilRoBERTa Run A (base data)                       | 5117 |     0.9293 |      0.8948 |   0.7984 | 0.8438 | 0.0295 |    0.9693 |
| External Kaggle corpus              | DistilRoBERTa Run B (+ Nazario)                       | 5117 |     0.93   |      0.874  |   0.8269 | 0.8498 | 0.0375 |    0.9747 |
| External Kaggle corpus              | Fusion v1 (TF-IDF base + header + URL)                | 5117 |     0.9416 |      0.8663 |   0.8939 | 0.8799 | 0.0434 |    0.9763 |
| External Kaggle corpus              | Fusion v2 (DistilRoBERTa B + header + URL)            | 5117 |     0.9312 |      0.8445 |   0.8735 | 0.8587 | 0.0506 |    0.9663 |
| External Kaggle corpus              | Fusion v3 (TF-IDF B + DistilRoBERTa B + header + URL) | 5117 |     0.9465 |      0.8655 |   0.9192 | 0.8915 | 0.045  |    0.9864 |


## Fusion weights

```
{
  "fusion_transformer": {
    "threshold": 0.16999999999999998,
    "coef": {
      "text_logit": 0.647,
      "header_logit": 0.239,
      "url_max": 0.064,
      "has_url": -0.531
    }
  },
  "fusion_ensemble": {
    "threshold": 0.33999999999999997,
    "coef": {
      "tfidf_logit": 1.305,
      "transformer_logit": 0.34,
      "header_logit": 0.157,
      "url_max": -0.344,
      "has_url": -0.777
    }
  }
}
```

## CPU latency (single email)

|                                   |   p50_ms |   p95_ms |
|:----------------------------------|---------:|---------:|
| TF-IDF + LR                       |      0.7 |      1.2 |
| DistilRoBERTa fp32                |    168.1 |    225.7 |
| DistilRoBERTa int8                |    107.8 |    141.3 |
| Attribution: integrated_gradients |   3522.4 |   4216.2 |
| Attribution: grad_x_input         |    576.6 |    669.9 |


## int8 quantisation agreement

```
{
  "n": 1000,
  "label_agreement_int8_vs_fp32": 0.988,
  "mean_abs_prob_diff_int8_vs_fp32": 0.01441161334514618,
  "label_agreement_cpu_fp32_vs_gpu": 1.0
}
```

## Explanation faithfulness (DistilRoBERTa, deletion test)

Top-5 removal on 100 phishing emails: Integrated Gradients 0.022, gradient x input -0.001, random 0.011.

LIME agreement: 0.60 of LIME's top-5 words are in the IG top-10.

## Training

```
{
  "A": {
    "epochs": [
      {
        "epoch": 1,
        "train_loss": 0.163711171439616,
        "val_f1": 0.9857663025488249,
        "seconds": 36.2
      },
      {
        "epoch": 2,
        "train_loss": 0.03419911481300369,
        "val_f1": 0.9900793650793651,
        "seconds": 35.1
      },
      {
        "epoch": 3,
        "train_loss": 0.010221688807709142,
        "val_f1": 0.9937397034596376,
        "seconds": 34.9
      }
    ],
    "train_seconds": 107.3,
    "n_train": 15989,
    "device": "NVIDIA GeForce RTX 4090"
  },
  "B": {
    "epochs": [
      {
        "epoch": 1,
        "train_loss": 0.17046765155933855,
        "val_f1": 0.9827928524156188,
        "seconds": 37.9
      },
      {
        "epoch": 2,
        "train_loss": 0.039199680363437704,
        "val_f1": 0.9887788778877887,
        "seconds": 37.4
      },
      {
        "epoch": 3,
        "train_loss": 0.015803858820486277,
        "val_f1": 0.9894109861019192,
        "seconds": 37.3
      }
    ],
    "train_seconds": 113.7,
    "n_train": 16749,
    "device": "NVIDIA GeForce RTX 4090"
  }
}
```
