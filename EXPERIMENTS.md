# Experiments log

All CV scores use grouped cross-validation (each user in a single fold). "Forward" scores train on cutoffs up to Oct 30
and predict new users at the Nov 10 cutoff, which mimics the test situation. Public LB = balanced accuracy on Kaggle.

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
| 9 | 30/11 | Blend 50% tuned LGBM (3 seeds) + 50% logreg | 0.7642 | 0.6984 | 0.6843 | forward AUC 0.750 -> 0.763, BA 0.694 -> 0.703; LB noise measured (std 0.029) |
| 10 | 30/11 | 31 daily cutoffs from Oct 11 (was 8 every 3 days), Trial 9 blend | 0.7578 | 0.6926 | 0.6826 | forward AUC 0.7535 -> 0.7643, BA 0.6957 -> 0.7062 |
| 11 | 02/12 | Framing test: one row per user, label = churned in log | 0.9977 | 0.9792 | 0.5205 | leakage artifact (cancel mid-session); near-perfect CV, near-random LB; framing rejected |
| 12 | 02/12 | Check: Trial 3 model, seed 42 -> 7 | 0.7540 | 0.6918 | 0.7015 | Trial 3 setup replicates (~0.70): not luck; final pick |
| 13 | 02/12 | Trial 3 setup + Trial 9 blend | 0.7611 | 0.6965 | 0.6960 | same ~0.70; setup matters more than model on test |
| 14 | 02/12 | 4 non-overlapping cutoffs (Oct 11, 21, 31, Nov 10), 44 features, LightGBM | 0.7471 | 0.6856 | 0.6997 | non-overlap keeps ~0.70; final pick |
| 15 | 02/12 | Same cutoffs, 63 features, blend | 0.7525 | 0.6898 | 0.6916 | still non-overlap level; extras add nothing visible on test |

**Overall pattern:** all five submissions with non-overlapping label windows (Trials 3, 12, 13, 14, 15) scored 0.69 to 0.70;
all five with overlapping windows (Trials 4, 5, 6, 9, 10) scored 0.683 to 0.687.