"""Part 2 (Émile): models, forward validation on several dates, blending and submission files."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

EVAL_DATES = pd.to_datetime(["2018-10-31", "2018-11-05", "2018-11-10"])


# ----------------------------------------------------------------------------- models
def make_lgbm(seed=42):
    """Default LightGBM (same settings as Stef's make_lgbm)."""
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=seed, verbose=-1)


def make_slow(seed=42):
    """Cautious LightGBM: smaller trees, more rows per split, half the features per tree, stronger penalty."""
    return lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.01, num_leaves=15, min_child_samples=200,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                              random_state=seed, verbose=-1)


def make_logreg(seed=None):
    """Linear baseline: fill gaps, signed log, rescale."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(lambda a: np.sign(a) * np.log1p(np.abs(a))),
                         StandardScaler(), LogisticRegression(max_iter=3000, C=0.3))


def fit_bag(make, X, y, seeds=(1, 2, 3, 4, 5)):
    """Train one model per seed; predict_proba = average. A single seed for models without randomness."""
    models = [make(s).fit(X, y) for s in seeds]

    class Bag:
        def predict_proba(self, Z):
            p = np.mean([m.predict_proba(Z)[:, 1] for m in models], axis=0)
            return np.column_stack([1 - p, p])
    return Bag()


# ----------------------------------------------------------------------------- forward validation
def train_cutoffs(all_cutoffs, eval_date, horizon=10, spacing=5):
    """Dates whose label window ends before eval_date; spacing=10 keeps every other 5-day date."""
    last = pd.Timestamp(eval_date) - pd.Timedelta(days=horizon)
    cuts = sorted(c for c in pd.to_datetime(all_cutoffs) if c <= last)
    if spacing == 10:
        cuts = [c for c in cuts if (cuts[-1] - c).days % 10 == 0]
    return cuts


def forward_predict(table, feats, make, eval_date, label_fn, horizon=10, spacing=5, seeds=(1,), n_folds=5):
    """Learn on earlier dates and other users, predict users at eval_date. Returns one prediction per eval row."""
    eval_date = pd.Timestamp(eval_date)
    ev = table[table["cutoff"] == eval_date].reset_index(drop=True)
    users = ev["userId"].unique()
    fold = pd.Series(np.random.RandomState(0).randint(0, n_folds, len(users)), index=users)
    cuts = train_cutoffs(table["cutoff"].unique(), eval_date, horizon, spacing)
    pool = table[table["cutoff"].isin(cuts)]
    pred = np.zeros(len(ev))
    for k in range(n_folds):
        held = set(fold.index[fold == k])
        tr = pool[~pool["userId"].isin(held)]
        m = ev["userId"].isin(held).values
        pred[m] = fit_bag(make, tr[feats], label_fn(tr), seeds).predict_proba(ev.loc[m, feats])[:, 1]
    return ev, pred


def ba_by_share(y, p, shares):
    """Balanced accuracy when flagging the riskiest X% (one value per share)."""
    return {s: balanced_accuracy_score(y, (p >= np.quantile(p, 1 - s)).astype(int)) for s in shares}


def rank_blend(preds):
    """Average of percentile ranks: every model counts equally whatever its probability scale."""
    df = pd.DataFrame(preds)
    return df.rank(pct=True).mean(axis=1).values


# ----------------------------------------------------------------------------- submission
def to_submission(proba_by_user, sample_path, out_path, share=0.42):
    """Flag the riskiest `share` of test users. Users without features get the median risk."""
    sub = pd.read_csv(sample_path)[["id"]]
    p = sub["id"].astype(str).map(pd.Series(proba_by_user))
    p = p.fillna(p.median())
    sub["target"] = (p >= p.quantile(1 - share)).astype(int)
    assert len(sub) == 2904 and set(sub["target"]) <= {0, 1}
    sub.to_csv(out_path, index=False)
    return sub
