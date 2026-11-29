"""Model, grouped cross-validation, threshold tuning and submission writing."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

META_COLS = ["userId", "target", "cutoff"]


def make_lgbm(**overrides):
    """LightGBM with our default settings; pass keyword arguments to change any of them."""
    params = dict(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMClassifier(**params)


def grouped_folds(y, groups, n_splits=5, seed=42):
    """Stratified folds where all rows of a user stay in the same fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def cross_validate(make_model, X, y, folds):
    """Out-of-fold probabilities: each row is predicted by a model that never saw its user."""
    oof = np.zeros(len(X))
    for k, (tr_idx, va_idx) in enumerate(folds):
        model = make_model()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        print(f"  fold {k}: AUC {roc_auc_score(y.iloc[va_idx], oof[va_idx]):.4f}")
    print(f"OOF AUC: {roc_auc_score(y, oof):.4f}")
    return oof


def best_threshold(y, proba, grid=None):
    """Threshold that maximizes balanced accuracy, and that score."""
    grid = np.arange(0.01, 0.30, 0.005) if grid is None else grid
    scores = [balanced_accuracy_score(y, (proba >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return grid[i], scores[i]


def make_submission(model, test_feats, features, threshold, sample_path, out_path):
    """Predict test users, apply the threshold, check the file and save it."""
    proba = pd.Series(model.predict_proba(test_feats[features])[:, 1], index=test_feats["userId"])
    sample = pd.read_csv(sample_path)

    sub = sample[["id"]].copy()
    sub["proba"] = sub["id"].map(proba).fillna(proba.mean())  # users without features get the mean
    sub["target"] = (sub["proba"] >= threshold).astype(int)

    assert len(sub) == len(sample)
    assert set(sub["target"].unique()) <= {0, 1}
    sub[["id", "target"]].to_csv(out_path, index=False)
    print(f"Saved {out_path} | share predicted churn: {sub['target'].mean():.1%}")
    return sub