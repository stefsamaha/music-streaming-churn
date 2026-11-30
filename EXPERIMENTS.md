| # | Date | Change | CV AUC | OOF BA | Public LB (BA) | Notes |
|---|---|---|---|---|---|---|
| 1 | 29/11 | Logistic regression, 44 features, 3 cutoffs | 0.7512 | – | – | baseline, not submitted |
| 2 | 29/11 | LightGBM default params, probabilities | 0.7539 | – | error | Kaggle needs 0/1, not probabilities |
| 3 | 29/11 | LightGBM + threshold tuned for balanced accuracy | 0.7539 | 0.6884 | 0.6978 | first valid submission |
| 4 | 29/11 | 8 cutoffs every 3 days (was 3 every 10) | 0.7596 | 0.6940 | 0.6871 | CV up, LB down 0.011: within public LB noise; kept |
| 5 | 29/11 | +19 behaviour features (63 total) | 0.7622 | 0.6963 | 0.6859 | CV up, 4/5 folds; LB flat; test flagged 47.9% |
| 6 | 29/11 | Dropped 22 history-dependent totals (41 features) | 0.7608 | 0.6950 | 0.6857 | same as T5 with fewer features; shift not removed; kept as base |
| 7 | 30/11 | 20-day horizon, 4 cutoffs Oct 21-30, Trial 6 features | 0.7552 | 0.6907 | 0.6719 | worse; only trial with no late cutoff -> recency hypothesis |
| 8 | 30/11 | Recency study (forward validation): fewer recent cutoffs vs more data | – | – | not submitted | more data wins (+0.028 AUC), recency rejected |
