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

---

## Part 2 (Émile): challenging the assumptions

"Forward AUC" = mean over three evaluation dates (Oct 31, Nov 5, Nov 10): train on earlier cutoffs, predict users not seen in training. Public LB = balanced accuracy on Kaggle. Unless stated, submissions flag a fixed share of test users (the riskiest X%).

| # | Date | Change | Forward AUC | Public LB (BA) | Notes |
|---|---|---|---|---|---|
| 16 | 07/12 | Rebuilt baseline: 32 rate features (no lifetime totals), 3 cutoffs, default LightGBM, 40% flagged | 0.745 | 0.6899 | Part 1 level reproduced with a simpler pipeline (nb 15) |
| 17 | 07/12 | Same model, share flagged 26 / 32 / 45 / 50 / 55% | – | 0.663 / 0.675 / 0.688 / 0.680 / 0.675 | Peak at 40–45%: the threshold is not the problem (nb 15) |
| 18 | 07/12 | Adversarial check, train users at Nov 10 vs test users at Nov 20 | adv. AUC 0.98 → 0.66 | – | 0.98 comes from `active_day_share` (÷40 vs ÷50 days); test users only moderately more engaged (nb 15) |
| 19 | 07/12 | Training rows re-weighted by test-likeness (adversarial odds) | – | 0.6841 | Rejected |
| 20 | 08/12 | Cutoffs every 5 days (7 cutoffs, 2.3× rows) | 0.754 | – | (nb 16) |
| 21 | 08/12 | + 31 timing features (last 3 days, days since key events, sessions, gaps, plan changes) | 0.756 | – | (nb 16) |
| 22 | 08/12 | + cautious LightGBM (15 leaves, 200 rows/leaf, 50% features/tree, λ=5, 1,200 trees) | 0.760 | 0.6948 (40%) / 0.6927 (42%) / 0.6915 (45%) | Best single model, ahead on every date (nb 16) |
| 23 | 08/12 | Part 1 model (44 features) replicated; alone at 42% | 0.742 | 0.6927 | Same public score as ours |
| 24 | 08/12 | Rank blend Part 1 model + ours, 42% | 0.759 | **0.7026** | Two different models beat each one on Kaggle |
| 25 | 08/12 | Our model with cutoffs every 10 days (no overlapping windows) | – | 0.6932 | Same features and model, only the spacing changes: no difference. The overlap pattern noted after Trial 15 is more likely due to the features/model of those trials than to the spacing (nb 17) |
| 26 | 08/12 | Label window 5 / 7 / 14 / 20 days (instead of 10) | – | 0.688 / 0.697 / 0.693 / 0.685 | 7–14 days equal, 10 kept (nb 17) |
| 27 | 08/12 | Rank blend of 5 models (Part 1 features ×2 spacings, ours 10d and 7d windows, logistic regression), 42% | **0.762** | **0.7026** | Best offline on average; **final choice** (nb 16) |
| 28 | 08/12 | Exploratory: train only on users active after the cutoff; CatBoost; a cutoff every day; user id / device / location / gender | −0.015 / −0.004 / +0.002 / no signal | – | All rejected (offline scripts, not in notebooks) |
| 29 | 08/12 | Churn definition: train on "cancel **or** downgrade" / "downgrade only" | see nb 17 | 0.6739 / 0.6500 | Both worse: on Kaggle churn = cancellation (nb 17) |

### Share experiment (Trial 17, Figure 2 in the report)

Same model (baseline LightGBM on 32 rate features, notebook 15), same ranking of test users; only the share of users flagged as churners changes. Files produced by `notebooks/15_rebuild_and_diagnose.ipynb` cells 7 (40%) and 10 (the others).

| Submission file | Share flagged | Public LB (BA) |
|---|---|---|
| `submissions/15_baseline_top26.csv` | 26% | 0.66253 |
| `submissions/15_baseline_top32.csv` | 32% | 0.67500 |
| `submissions/15_baseline_top40.csv` | 40% | 0.68992 |
| `submissions/15_baseline_top45.csv` | 45% | 0.68842 |
| `submissions/15_baseline_top50.csv` | 50% | 0.68019 |
| `submissions/15_baseline_top55.csv` | 55% | 0.67468 |

Peak flat between 40 and 45%; 42% chosen for every Part 2 submission as the mid-plateau.

### Final rank blend: the 5 members and the 2 blends (Trials 22–27)

Each member differs from at least one other by features, model family, cutoff spacing, or label window. Tree members (S, S5, V, V7) average 5 seeds in the final submission; `forward AUC` columns below use a single seed each. Produced by `notebooks/16_features_model_blend.ipynb` cell 11.

| Member | Features | Model | Cutoff spacing | Window | Forward AUC (mean) | Public LB (BA, 42% flagged) |
|---|---|---|---|---|---|---|
| S | Stef's 44 (lifetime totals) | default LightGBM | every 10 days | 10 days | 0.7424 | 0.6927 |
| S5 | Stef's 44 | default LightGBM | every 5 days | 10 days | 0.7492 | – (offline only) |
| V | our 63 (rate + timing) | cautious LightGBM | every 5 days | 10 days | 0.7595 | 0.6927 |
| V7 | our 63 | cautious LightGBM | every 5 days | **7 days** | 0.7539 | 0.69721 (same file as Trial 26 "7 days") |
| L | our 63 | logistic regression | every 5 days | 10 days | 0.7439 | – (offline only) |

| Blend | Members | Forward AUC (mean) | Public LB (BA, 42% flagged) | Selected |
|---|---|---|---|---|
| 2-model | S + V | 0.7585 | **0.7026** | second submission (Trial 24) |
| 5-model | S + S5 + V + V7 + L | **0.7615** | **0.7026** | **first submission** (Trial 27, `16_blend5_top42.csv`) |

Kaggle cannot separate the two blends (identical public score); the 5-model blend was selected first because it is consistently best on all three forward dates.

**Part 2 conclusion.** The threshold and the target definition of Part 1 were right. What improved the score was a better ranking: timing features, a cautious model and, above all, blending different models (0.693 → 0.7026). Final selected submissions: Trial 27 (5-model blend) and Trial 24 (2-model blend).
