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
- We ran **13 documented trials**, changing one thing at a time, with every decision logged in [`EXPERIMENTS.md`](EXPERIMENTS.md).
- Two lessons shaped the final result:
  1. The **public leaderboard is very noisy** (about ±0.03 for the same model), so small improvements cannot be confirmed on it.
  2. The **simplest training setup** (3 dates, 10 days apart) scored best on the real test set, consistently across three submissions,
     even though our validation preferred more complex setups.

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

We also tested extensions (3-day windows, session length, time since key events, plan changes) and a version without
running totals. They changed validation scores by less than 0.005 and did not move the leaderboard.

### 3. Validation

- **Grouped cross-validation.** A user appears at several cutoffs, so all their rows stay in the same fold.
  Otherwise the model would be tested on people it has already seen.
- **Forward validation.** Train on earlier cutoffs, then predict **new users at a later date**. This mimics the test situation
  and became our main tool for comparing ideas.

### 4. Models and threshold

- **LightGBM** (gradient-boosted trees) as the main model, with **logistic regression** as a simple baseline.
- A **blend**: a tuned LightGBM averaged over 3 random seeds, combined 50/50 with logistic regression.
  Trees and a linear model make different mistakes, so averaging cancels part of each.
- Kaggle expects 0/1 predictions, so we choose the **probability threshold** that maximizes balanced accuracy
  on out-of-fold predictions. With ~5% churners, the best threshold is low (~0.05).

---

## How the project evolved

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

Full details, CV scores and notes for every trial: [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Results

### Final submissions

| Submission | Setup | Public LB |
|---|---|---|
| Trial 12 | LightGBM, 3 cutoffs 10 days apart, 44 features | **0.7015** |
| Trial 13 | Same setup, blend of tuned LightGBM + logistic regression | 0.6960 |

Both use the setup that scored best on the real test set. The second relies less on a single random seed.

### Why the leaderboard did not follow our validation

**The public leaderboard is noisy.** We simulated it by scoring our predictions on random samples of users of the same size.
For the same model, the score varies with a standard deviation of about **0.03**, purely from which users are included.
Comparing two models on the same users is just as uncertain when their true difference is around 0.01.
Most of our improvements were of that size, so they could not show on the leaderboard.

**But one difference was consistent.** Every submission using the Trial 3 setup scored about **0.70** (three submissions),
and every later setup scored about **0.685** (five submissions). The main difference is how cutoffs are spaced:

- in Trial 3, cutoffs are **10 days apart**, so label windows do not overlap and each cancellation is counted **once**;
- in later setups, cutoffs are 3 days apart or daily, so the same cancellation appears as a positive **several times**,
  seen from different distances.

This changes what the model learns in a way our validation, built with the same overlapping windows, cannot detect.
It is our best explanation, not a proven one.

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

- **The time window of the test target is unknown.** We assumed 10 days.
- **The model flags more test users than train users** (about 44% vs 30%). Test users differ from train users
  (more active, more often paid), and we could not fully explain the gap.
- **Small improvements cannot be confirmed** on the public leaderboard because of its noise.
- **Next step worth testing:** non-overlapping cutoffs combined with the extended features and the blend,
  to check whether the cutoff spacing is really what drives the test score.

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
├── reports/report_part2.pdf    # Part 2 report (3 pages)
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
- `02_labeling.ipynb` then `03_features.ipynb` build the labels and base features (saved in `data/`).
- `13_check_seed.ipynb` produces the two final submissions in `submissions/`.
- The other notebooks reproduce each trial. Notebook 06 saves feature tables reused by notebooks 07 to 12.
- Part 2: run `15`, `16`, `17` in order. `16_features_model_blend.ipynb` produces the best submission (`submissions/16_blend5_top42.csv`).