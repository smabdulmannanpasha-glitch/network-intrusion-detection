# Network Intrusion Detection — Evaluation Report

## Dataset Summary (NSL-KDD: `BENIGN` vs `ATTACK`)

| Split | Raw Rows | Clean Rows | BENIGN | ATTACK |
| --- | ---: | ---: | ---: | ---: |
| Train (`KDDTrain+.txt`) | 125,973 | 125,973 | 67,343 | 58,630 |
| Test (`KDDTest+.txt`) | 22,544 | 22,544 | 9,711 | 12,833 |

## Model Comparison (Positive Class: `ATTACK`)

| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.8153 | 0.9599 | 0.7051 | 0.8130 | 3.776 |
| Random Forest | 0.7795 | 0.9689 | 0.6331 | 0.7658 | 2.369 |

## Decision Tree

Confusion matrix (`rows = actual`, `cols = predicted`):

| Actual \ Predicted | BENIGN | ATTACK |
| --- | ---: | ---: |
| BENIGN | 9,333 | 378 |
| ATTACK | 3,785 | 9,048 |

```text
precision    recall  f1-score   support

      BENIGN     0.7115    0.9611    0.8176      9711
      ATTACK     0.9599    0.7051    0.8130     12833

    accuracy                         0.8153     22544
   macro avg     0.8357    0.8331    0.8153     22544
weighted avg     0.8529    0.8153    0.8150     22544
```

## Random Forest

Confusion matrix (`rows = actual`, `cols = predicted`):

| Actual \ Predicted | BENIGN | ATTACK |
| --- | ---: | ---: |
| BENIGN | 9,450 | 261 |
| ATTACK | 4,709 | 8,124 |

```text
precision    recall  f1-score   support

      BENIGN     0.6674    0.9731    0.7918      9711
      ATTACK     0.9689    0.6331    0.7658     12833

    accuracy                         0.7795     22544
   macro avg     0.8181    0.8031    0.7788     22544
weighted avg     0.8390    0.7795    0.7770     22544
```
