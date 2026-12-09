# Predicting churn on a music streaming service

Final project for the X-HEC *Python for Data Science* course, run as a Kaggle competition.
The goal is to predict which users of a music streaming app will cancel their subscription, using only their activity logs.

**Best public score: 0.7026 balanced accuracy** (Part 2, blend of 5 models). Part 1 best: 0.7015.

- **Part 1 (Stefanie Samaha, Trials 1–15):** problem framing, labels, features, models, leaderboard noise study.
- **Part 2 (Émile Bassil, Trials 16–29):** challenging Part 1's assumptions, see [Part 2](#part-2-challenging-the-assumptions-émile-bassil) and [`reports/report_part2.pdf`](reports/report_part2.pdf).

---

## Summary

- The raw data is an **event log** (every song, like, ad, page visit), so the first job was to turn it into **one row per user**.
- The EDA showed that **test users have not cancelled yet**. So we built training labels that copy that situation:
  pick a date in the past, describe each user up to that date, and check whether they cancel in the **following 10 days**.
- We ran **29 documented trials**, changing one thing at a time, with every decision logged in [`EXPERIMENTS.md`](EXPERIMENTS.md).
- Two lessons shaped the final result:
  1. The **public leaderboard is very noisy** (about ±0.03 for the same model), so small improvements cannot be confirmed on it.
  2. **Better ranking** — not a different training setup — is what moved the test score. A 5-model rank blend
     (timing features, a cautious LightGBM, logistic regression, Part 1's 44-feature model at two cutoff spacings, 42% flagged)
     improved forward AUC from 0.745 to 0.762 and the public score from ~0.690 to **0.7026**.

---

## The problem

We are given the activity log of a music streaming service between **October 1 and November 20, 2018**.
For each user in the test set, we predict **1 (will churn)** or **0 (will stay)**.

Submissions are scored with **balanced accuracy**:

> balanced accuracy = (share of churners correctly flagged + share of non-churners correctly identified) / 2

Each class counts equally, so predicting "everyone stays" only scores 0.5, however rare churners are.

---

## The data

| File | Content |
|---|---|
| `train.parquet` | 17.5M events from 19,140 users |
| `test.parquet` | 4.4M events from 2,904 other users |
| `example_submission.csv` | expected format: `id,target` |

Each row is one action by one user: the page visited (`NextSong`, `Thumbs Up`, `Roll Advert`, `Downgrade`...),
the time, the session, the plan (free or paid), and the registration date.

---

## What the data told us

1. **One row is one event, not one user.** A typical user has about 540 events, so everything must be summarized per user.
2. **Churn is marked by the `Cancellation Confirmation` page.** Each churner has exactly one, and 22% of train users cancel
   during the 50 days. (`Downgrade` is a move from paid to free, not churn.)
3. **Test users contain no cancellation, and they are still active.** Only 22% of them were inactive in the last week of the log,
   against 88% of train users who cancelled and 33% of those who stayed. So test users have not churned yet:
   **the task is to predict churn after November 20**.
4. **Test contains activity that train does not have.** About 15% of test events are logged-out or guest visits, which never
   appear in train. We keep only logged-in events in test, so features are computed the same way in both sets.
5. **Lifetime averages barely separate churners from non-churners.** Churners give slightly more thumbs down and see slightly
   more ads, but the differences are small. The useful signal is in **recent behaviour**.

---

## Approach

### 1. Labels that match the test situation

Since test users are still active and we must predict what happens next, we "rewind time" inside the training data:

```
Oct 1 ────────────────── cutoff ───────── cutoff + 10 days
   ←── features: what we "see" ──→ │ ←─ label window ─→
```

- pick a **cutoff date**,
- describe each user using only events **before** the cutoff,
- label them **1** if they cancel in the **10 days after** the cutoff, **0** otherwise,
- leave out users who had already cancelled before the cutoff.

Repeating this at several cutoffs gives more training examples. About 5% of users cancel in any 10-day window.

### 2. Features

The base feature set (44 features) describes each user before the cutoff:

| Group | Examples | Why |
|---|---|---|
| Usage | songs, sessions, active days, listening hours | overall engagement |
| Experience | thumbs up/down, ads, errors, per song | is the service frustrating? |
| Recent activity | songs, events, active days in the last 7 and 14 days | churners slow down before leaving |
| Trends | songs in the last 7 days vs the 7 days before | is usage dropping? |
| Recency | days since the last event | how long they have been away |
| Plan and tenure | share of time on the paid plan, current plan, days since registration | free users see ads; newer users churn more |

We also tested extensions in Part 1 (3-day windows, session length, time since key events, plan changes) and a
version without running totals. On Part 1's grouped CV they changed validation scores by less than 0.005 and did
not move the leaderboard — a result Part 2 revisited: put in a single stack with the 32 rate features and the
cautious LightGBM, the same 31 timing features lift forward AUC from 0.754 to 0.756 and the full stack (with
blending) lifts public LB from ~0.690 to 0.7026. The Part 1 reading ("extensions don't help") held for the
features in isolation; the Part 2 reading is that they help as part of a more diverse ensemble.

### 3. Validation

- **Grouped cross-validation.** A user appears at several cutoffs, so all their rows stay in the same fold.
  Otherwise the model would be tested on people it has already seen.
- **Forward validation.** Train on earlier cutoffs, then predict **new users at a later date**. This mimics the test situation
  and became our main tool for comparing ideas.

### 4. Models and threshold

- **LightGBM** (gradient-boosted trees) is the main model, with **logistic regression** as a simple baseline.
- **Final submission:** a **rank blend of 5 models**, retrained on all cutoffs with 5 seeds averaged per tree model
  ([`notebooks/16_features_model_blend.ipynb`](notebooks/16_features_model_blend.ipynb)):

  | Member | Features | Model | Cutoffs | Window |
  |---|---|---|---|---|
  | S | Part 1's 44 features (with lifetime totals) | default LightGBM | every 10 days | 10 days |
  | S5 | Part 1's 44 | default LightGBM | every 5 days | 10 days |
  | V | 63 features (32 rate + 31 timing) | cautious LightGBM (15 leaves, 200 min/leaf, λ=5, 1,200 trees at lr 0.01) | every 5 days | 10 days |
  | V7 | 63 features | cautious LightGBM | every 5 days | **7 days** |
  | L | 63 features | logistic regression (median-imputed, signed-log, standardised, C=0.3) | every 5 days | 10 days |

  The blend averages each member's **percentile rank** of the test users (not raw probabilities), so no member
  dominates through its probability scale.
- **Decisions, not probabilities.** Kaggle expects 0/1, and balanced accuracy with ~5% positives rewards flagging
  roughly the right share of users. Part 1 picked the probability threshold that maximised OOF balanced accuracy
  (~0.05, ~30% of users flagged in validation but 36–48% on test, depending on the model). Part 2 confirmed on Kaggle (6 submissions, same
  model, share from 26% to 55%, see Figure 2 in the report and [`notebooks/15_rebuild_and_diagnose.ipynb`](notebooks/15_rebuild_and_diagnose.ipynb))
  that the public score peaks flat between 40 and 45%, so we **flag a fixed 42% of test users** — the riskiest
  according to the blended ranking. Using a share rather than a probability threshold also makes rank blending
  possible, since only the ordering of users matters.

---

## How the project evolved

The project runs in two phases. **Part 1 (Trials 1–15, Stefanie)** established the framing, features and threshold,
reaching public **0.7015** with a 3-cutoff LightGBM. **Part 2 (Trials 16–29, Émile)** started from Part 1's best setup
and two unexplained facts (validation gains that never reached the leaderboard; 44–48% of test users flagged against
~30% in training) and improved the ranking to public **0.7026** with a 5-model rank blend.

### Part 1 — Trials 1–15 (`04_model.ipynb` → `14_trial_non_overlapping.ipynb`)

| Trial | Idea | Outcome | Public LB |
|---|---|---|---|
| 1–2 | Baselines: logistic regression, LightGBM | CV AUC 0.751 vs 0.754; first upload rejected (probabilities instead of 0/1) | – |
| 3 | LightGBM, 3 cutoffs, threshold tuned for balanced accuracy | first valid submission | 0.6978 |
| 4 | 8 cutoffs instead of 3 | better CV | 0.6871 |
| 5 | +19 behaviour features | small CV gain | 0.6859 |
| 6 | Remove running totals that grow with history length | same scores with fewer features | 0.6857 |
| 7 | 20-day label window | no gain | 0.6719 |
| 8 | Recent data vs more data (offline only) | more data wins | – |
| 9 | Blend of tuned LightGBM + logistic regression | best forward validation (AUC 0.750 → 0.763) | 0.6843 |
| 10 | One cutoff per day from Oct 11 | forward AUC +0.011 | 0.6826 |
| 11 | Classic framing: one row per user, label = churned in the log | 0.998 in CV, near-random on test | 0.5205 |
| 12 | Trial 3 again, new random seed | Trial 3 result replicates | **0.7015** |
| 13 | Trial 3 setup + blend | same level | 0.6960 |

### Part 2 — Trials 16–29 (`15_rebuild_and_diagnose.ipynb`, `16_features_model_blend.ipynb`, `17_assumption_tests.ipynb`)

Every ranking decision is kept only if it improves forward AUC on *all three* dates (Oct 31, Nov 5, Nov 10). Kaggle is
used only for what offline cannot judge: the share of users flagged (Figure 2 in the report) and the definition of the target.

| Trials | Idea | Forward AUC | Public LB |
|---|---|---|---|
| 16 | Rebuilt baseline: 32 rate features, 3 cutoffs, default LightGBM, 40% flagged | 0.745 | 0.6899 |
| 17 | Same model, 6 shares flagged (26 / 32 / 40 / 45 / 50 / 55%) → **42% chosen** | – | 0.663 / 0.675 / 0.690 / 0.688 / 0.680 / 0.675 |
| 18–19 | Adversarial check and sample re-weighting: train and test differ only moderately | adv 0.98 → 0.66 | 0.6841 (re-weighted) |
| 20 | Cutoffs every 5 days (2.3× more rows) | 0.754 | – |
| 21 | + 31 timing features (63 total) | 0.756 | – |
| 22 | + cautious LightGBM (member **V**: 15 leaves, 200 min/leaf, λ=5, 1,200 trees) | 0.760 | 0.6927 (42%) |
| 23 | Part 1 model (member **S**) at 42% | 0.742 | 0.6927 |
| 24 | Rank blend **S + V**, 42% (second submission) | 0.759 | **0.7026** |
| 25 | Cutoffs every 10 days (no overlap) — same model | – | 0.6932 (= 0.6927 w/ overlap) |
| 26 | Label window 5 / 7 / 14 / 20 days | – | 0.688 / 0.697 / 0.693 / 0.685 |
| 27 | Rank blend of **5 models** (S, S5, V, V7, L), 42% (**final submission**) | **0.762** | **0.7026** |
| 28 | Rejected explorations (CatBoost, daily cutoffs, user id / device / gender, active-only training) | | – |
| 29 | "Cancel or downgrade" / "downgrade only" | | 0.674 / 0.650 |

Full details, CV scores, forward AUCs and notes for every trial: [`EXPERIMENTS.md`](EXPERIMENTS.md). Three-page write-ups: [`reports/report.pdf`](reports/report.pdf) (overall) and [`reports/report_part2.pdf`](reports/report_part2.pdf) (Part 2 narrative).

---

## Results

### Final submissions

| # | Submission | Setup | Public LB |
|---|---|---|---|
| 1 (selected) | **Rank blend of 5 models**, 42% flagged (`submissions/16_blend5_top42.csv`) | S + S5 + V + V7 + L — see "Models and threshold" above | **0.7026** |
| 2 (selected) | **Rank blend S + V**, 42% flagged (`submissions/16_blend_S_V_top42.csv`) | Part 1's 44-feature LightGBM + Part 2's 63-feature cautious LightGBM | **0.7026** |

Kaggle gives both blends the same public score; the 5-model blend is the first selected submission because it is the
one with a consistent forward-AUC gain on all three evaluation dates (0.7615 vs 0.7595 for the strongest single member).
The 2-model blend is kept as the second because it is the smallest interesting blend (one "S" model, one "V" model,
no feature or window overlap).

Part 1's best standalone submission was Trial 12 (LightGBM, 3 cutoffs 10 days apart, 44 features, public 0.7015);
it remains the simplest baseline that reproduces the ~0.70 level and the starting point of Part 2.

### Why the leaderboard did not follow our validation

**The public leaderboard is noisy.** We simulated it by scoring our predictions on random samples of users of the same size.
For the same model, the score varies with a standard deviation of about **0.03**, purely from which users are included.
Comparing two models on the same users is just as uncertain when their true difference is around 0.01.
Most of our Part 1 improvements were of that size, so they could not show on the leaderboard.

**Part 1 proposed overlap as the explanation, Part 2 tested and rejected it.** Part 1 noticed a pattern: three Trial 3
submissions scored ~0.70, five later ones (Trials 4–10, with cutoffs 3 days apart or daily) scored ~0.685. The proposed
cause was **overlapping label windows** — cutoffs closer than the 10-day window make the same cancellation appear as a
positive several times, seen from different distances. Part 2 tested this directly in Trial 25
([`notebooks/17_assumption_tests.ipynb`](notebooks/17_assumption_tests.ipynb)): same features, same model, only the
cutoff spacing changing — every 5 days (overlapping windows) vs every 10 days (non-overlapping).
Public LB: **0.6927 vs 0.6932**, a 0.0005 gap, well inside the ±0.025 noise.
**Cutoff spacing is not the cause.** The ~0.015 Part 1 pattern is most likely noise plus confounding (Trials 4–10
changed features and models as well as spacing, so the pairwise comparison with Trial 3 is not clean), and the public
LB simply cannot adjudicate 0.01-sized differences.

**What Part 2 did instead.** Move every ranking decision to a **forward exam on three dates** (Oct 31, Nov 5, Nov 10),
and use Kaggle only for what offline cannot judge: the share of users flagged (6 submissions, peak at 40–45%) and the
definition of the target. On the forward exam, timing features, a cautious LightGBM and a rank blend of 5 different
models each add a small but consistent gain, and together they move the public score from ~0.690 to 0.7026.

---

## What didn't work, and why

- **More features.** Gains below 0.005 in validation: the base features already captured most of the signal.
- **A longer label window (20 days).** No improvement, and fewer usable cutoffs.
- **Favouring recent training data.** Training only on the latest dates lost 0.028 AUC: more data beats more recent data.
- **The classic framing** (one row per user, label = "cancelled during the log").
  It scored **0.998 AUC** in cross-validation and **0.52** on Kaggle. Users cancel *while using the app*, so a churner's
  history always ends right after activity. The model learned that shortcut, which does not exist for test users.
  This is a textbook case of leakage, and it confirmed that our cutoff-based labels were the right choice.

---

## Limitations and next steps

- **The time window of the test target is unknown.** We assumed 10 days. Trial 26 showed 7, 10 and 14 days score the
  same on Kaggle (0.697 / 0.693 / 0.693), so the assumption is defensible but not settled within that range.
- **Small improvements cannot be confirmed** on the public leaderboard because of its noise (std ≈ 0.025–0.03).
  Only effects clearly above that threshold can be read off a single submission.
- **The 5-model blend is the limit of this approach.** Adding more members (CatBoost, active-only training,
  daily cutoffs, user id / device / gender; Trial 28) did not help on the forward exam.
- **Not yet tested:** calibrating the share of users flagged on the forward exam the way we calibrated it on Kaggle,
  to see whether 42% is also offline-optimal; using the private half of the leaderboard (available after the deadline)
  to confirm which of the two 0.7026 blends generalises better.
- **Also not tested:** stacking (training a meta-model on out-of-fold member predictions) instead of a simple rank
  blend. With only 5 members and strongly correlated tree outputs (Spearman 0.95+), the expected gain is small but
  non-zero.

---

## Part 2: challenging the assumptions (Émile Bassil)

Part 2 starts from Part 1's best setup (public 0.7015) and two unexplained facts: validation gains never reached the leaderboard, and the model flagged 44–48% of test users versus ~30% of training rows. Full story in [`reports/report_part2.pdf`](reports/report_part2.pdf); every trial is logged in `EXPERIMENTS.md` (Trials 16–29).

**Best public score: 0.7026** (blend of 5 models, notebook 16).

### How Part 2 worked
- Rebuild a simpler baseline first (32 rate features, same labels): public 0.690, Part 1's level.
- Change one thing at a time.
- Judge rankings with a **forward exam on three dates** (Oct 31, Nov 5, Nov 10): learn on earlier cutoffs, predict other users 10 days later. A change is kept only if it helps on all three.
- Use Kaggle only for what offline cannot judge: the threshold and the definition of the target (the public score carries about ±0.025 of luck).

### What we found
| Question | Answer |
|---|---|
| Is the threshold wrong (too many test users flagged)? | No. Same model, share flagged varied 26–55%: the score peaks at 40–45%, what the threshold already flagged. |
| Are test users a different population? | Only moderately. The adversarial AUC of 0.98 was an artifact of `active_day_share` (÷40 days at Nov 10 vs ÷50 at Nov 20); without period-based features it is 0.66. |
| Does the ranking improve? | Yes: cutoffs every 5 days, 31 timing features, a cautious LightGBM, then a blend of 5 different models (forward AUC 0.745 → 0.762). |
| Is 10 days the right window? | 7, 10 and 14 days score the same; 5 and 20 are worse. |
| Does cutoff spacing matter (Part 1's overlap hypothesis)? | Not with the same features and model: every 10 vs every 5 days scores 0.693 vs 0.693. |
| Does a downgrade count as churn? | No: models trained on downgrades score 0.674 / 0.650. Churn = cancellation, as Part 1 assumed. |

### Part 2 files
```
├── notebooks/
│   ├── 15_rebuild_and_diagnose.ipynb   # baseline, threshold study, train vs test check
│   ├── 16_features_model_blend.ipynb   # timing features, cautious LightGBM, 5-model blend (final)
│   └── 17_assumption_tests.ipynb       # label window, cutoff spacing, churn definition
├── src/
│   ├── features_v2.py                  # loading, labels (any window / definition), 63 features
│   └── modeling_v2.py                  # models, forward validation, rank blend, submission
└── reports/report_part2.pdf            # 3-page report of the Part 2 thought process
```
Run order: put the Kaggle files in `data/`, then run notebooks 15, 16, 17 (16 saves the tables that 17 reuses). Notebook 16 reproduces the final submission `submissions/16_blend5_top42.csv`.

---

## Repository structure

```
├── data/                       # Kaggle files and intermediate tables (not committed)
├── notebooks/
│   ├── 01_eda.ipynb                        # exploration, train vs test
│   ├── 02_labeling.ipynb                   # cutoff-based labels
│   ├── 03_features.ipynb                   # base features (44)
│   ├── 04_model.ipynb                      # baselines, threshold, Trials 1-3
│   ├── 05_trial_more_cutoffs.ipynb         # Trial 4
│   ├── 06_trial_new_features.ipynb         # Trial 5
│   ├── 07_trial_history_invariant.ipynb    # Trial 6
│   ├── 08_trial_horizon_20d.ipynb          # Trial 7
│   ├── 09_trial_recency.ipynb              # Trial 8
│   ├── 10_trial_ensemble.ipynb             # Trial 9 + leaderboard noise study
│   ├── 11_trial_daily_cutoffs.ipynb        # Trial 10
│   ├── 12_trial_user_end_framing.ipynb     # Trial 11
│   ├── 13_check_seed.ipynb                 # Trials 12-13 (final submissions)
│   ├── 14_trial_non_overlapping.ipynb      # Trials 14-15
│   ├── 15_rebuild_and_diagnose.ipynb       # Part 2: Trials 16-19
│   ├── 16_features_model_blend.ipynb       # Part 2: Trials 20-24, 27 (final submission)
│   └── 17_assumption_tests.ipynb           # Part 2: Trials 25-26, 29
├── src/
│   ├── features.py             # loading events, labels, features
│   ├── modeling.py             # models, validation, threshold, submission
│   ├── features_v2.py          # Part 2: labels for any window/definition, 63 features
│   └── modeling_v2.py          # Part 2: forward validation on 3 dates, rank blend, submission
├── reports/
│   ├── report.pdf              # overall write-up for the defence (2 pages + figure)
│   ├── report.tex              # source of report.pdf
│   ├── fig_share.pdf           # Figure 2: public score vs share of users flagged
│   └── report_part2.pdf        # Part 2 narrative report (3 pages)
├── submissions/                # generated files (not committed)
├── EXPERIMENTS.md              # log of every trial
├── requirements.txt
└── README.md
```

Each notebook starts with its goal and hypothesis and ends with its observations and takeaways.

---

## Reproducing the results

**1. Set up the environment**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Add the data**
Download the competition files from Kaggle and put them in `data/`.

**3. Run the notebooks**
- **The final selected submissions** are produced by Part 2's `16_features_model_blend.ipynb`:
  `submissions/16_blend5_top42.csv` (5-model rank blend, public 0.7026) and `submissions/16_blend_S_V_top42.csv`
  (2-model rank blend, public 0.7026). Run order for Part 2: `15` → `16` → `17` (notebook 16 saves the tables that 17 reuses).
- **Part 1 reproduction:** `02_labeling.ipynb` then `03_features.ipynb` build the labels and base features (saved in `data/`).
  `13_check_seed.ipynb` produces Part 1's two selected submissions (Trial 12, public 0.7015; Trial 13, 0.6960).
  The other Part 1 notebooks reproduce each trial. Notebook 06 saves feature tables reused by notebooks 07 to 12.