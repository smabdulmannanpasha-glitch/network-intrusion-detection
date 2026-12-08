# Network Intrusion Detection — Multi-Class Attack Classification Report

## Dataset Summary (NSL-KDD 5-Class: Normal, DoS, Probe, R2L, U2R)

| Split | Raw Rows | Clean Rows |
| --- | ---: | ---: |
| Train (`KDDTrain+.txt`) | 125,973 | 125,973 |
| Test (`KDDTest+.txt`) | 22,544 | 22,544 |

### Train class distribution

| Class | Count |
| --- | ---: |
| Normal | 67,343 |
| DoS | 45,927 |
| Probe | 11,656 |
| R2L | 995 |
| U2R | 52 |

### Test class distribution

| Class | Count |
| --- | ---: |
| Normal | 9,711 |
| DoS | 5,741 |
| Probe | 1,106 |
| R2L | 2,199 |
| U2R | 3,787 |

## Overall Metrics

- Accuracy: 0.7209
- Precision (macro): 0.7360
- Recall (macro): 0.5960
- F1 (macro): 0.5049
- Precision (weighted): 0.7385
- Recall (weighted): 0.7209
- F1 (weighted): 0.6213
- Train time: 3.595s

## Per-Class Metrics

| Class | Precision | Recall | F1 | Support | Intrusion | Recommended Control |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Normal | 0.6451 | 0.9720 | 0.7755 | 9,711 | No | Monitor |
| DoS | 0.9510 | 0.9847 | 0.9676 | 5,741 | Yes | Rate-limit / drop flood packets |
| Probe | 0.5815 | 1.0000 | 0.7354 | 1,106 | Yes | Block source IP on firewall |
| R2L | 0.8868 | 0.0214 | 0.0417 | 2,199 | Yes | Rotate credentials + enforce MFA |
| U2R | 0.6154 | 0.0021 | 0.0042 | 3,787 | Yes | Isolate host + revoke privileges |

## Classification Report

```text
              precision    recall  f1-score   support

      Normal     0.6451    0.9720    0.7755      9711
         DoS     0.9510    0.9847    0.9676      5741
       Probe     0.5815    1.0000    0.7354      1106
         R2L     0.8868    0.0214    0.0417      2199
         U2R     0.6154    0.0021    0.0042      3787

    accuracy                         0.7209     22544
   macro avg     0.7360    0.5960    0.5049     22544
weighted avg     0.7385    0.7209    0.6213     22544

```

## Artifacts

- `multiclass_rf_model.joblib` — trained pipeline (preprocessor + Random Forest)
- `multiclass_confusion_matrix.png` — confusion matrix heatmap
- `multiclass_top_features.png` — top feature importances
- `multiclass_metrics.json` — full metrics JSON
- `multiclass_metrics.csv` — per-class metrics CSV
