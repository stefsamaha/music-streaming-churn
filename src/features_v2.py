"""Part 2 (Émile): loading, labels and features used in notebooks 15-17.

Everything is computed from events strictly before a cutoff date, so features never see the future.
Stef's original functions stay untouched in src/features.py.
"""
import numpy as np
import pandas as pd

LOG_START = pd.Timestamp("2018-10-01")
TEST_CUTOFF = pd.Timestamp("2018-11-20")

PAGES = {"song": "NextSong", "thumbs_up": "Thumbs Up", "thumbs_down": "Thumbs Down",
         "ad": "Roll Advert", "error": "Error", "friend": "Add Friend",
         "playlist": "Add to Playlist", "downgrade": "Downgrade",
         "submit_downgrade": "Submit Downgrade", "upgrade": "Upgrade",
         "help": "Help", "settings": "Settings", "logout": "Logout"}

# Columns that grow with the amount of history (not used in Part 2 features)
COLS = ["userId", "ts", "page", "sessionId", "level", "auth", "registration"]


# ----------------------------------------------------------------------------- loading
def load_events_v2(path, logged_in_only=False):
    """Event log with 1/0 flags per action. Test: keep logged-in events only, like train."""
    df = pd.read_parquet(path, columns=COLS)
    if logged_in_only:
        df = df[df["auth"] == "Logged In"]
    df["userId"] = df["userId"].astype(str)
    df["time"] = pd.to_datetime(df["ts"], unit="ms")
    df["date"] = df["time"].dt.normalize()
    for name, page in PAGES.items():
        df[name] = (df["page"] == page).astype("int8")
    df["cancel"] = (df["page"] == "Cancellation Confirmation").astype("int8")   # label only
    df["paid"] = (df["level"] == "paid").astype("int8")
    df = df.drop(columns=["ts", "page", "level", "auth"])
    return df.sort_values(["userId", "time"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- labels
def event_times(df):
    """First cancellation time per user, and all downgrade times (for the downgrade test)."""
    cancel = df.loc[df["cancel"] == 1].groupby("userId")["time"].min()
    downs = df.loc[df["submit_downgrade"] == 1, ["userId", "time"]]
    return cancel, downs


def label_frame(df, cutoff, cancel, downs):
    """Users still customers at the cutoff, with days until their cancellation / next downgrade."""
    cutoff = pd.Timestamp(cutoff)
    users = df.loc[df["time"] < cutoff, "userId"].unique()
    lab = pd.DataFrame({"userId": users})
    ct = lab["userId"].map(cancel)
    lab = lab[ct.isna() | (ct >= cutoff)].copy()                                  # drop users already gone
    lab["days_to_cancel"] = (lab["userId"].map(cancel) - cutoff).dt.total_seconds() / 86400
    nxt = downs[downs["time"] >= cutoff].groupby("userId")["time"].min()
    lab["days_to_down"] = (lab["userId"].map(nxt) - cutoff).dt.total_seconds() / 86400
    lab["cutoff"] = cutoff
    return lab


def target(table, horizon=10, event="cancel"):
    """1 if the event happens within `horizon` days after the cutoff."""
    c = table["days_to_cancel"] < horizon
    d = table["days_to_down"] < horizon
    return {"cancel": c, "downgrade": d, "either": c | d}[event].astype(int)


# ----------------------------------------------------------------------------- features
def build_rate_features(df, cutoff):
    """32 features: recent windows, rates, trends, recency, plan, tenure (no lifetime totals)."""
    cutoff = pd.Timestamp(cutoff)
    ev = df[df["time"] < cutoff]
    days_ago = (cutoff - ev["time"]).dt.total_seconds() / 86400
    g = ev.groupby("userId")
    f = pd.DataFrame(index=g.size().index)
    for w in [7, 14]:
        r = ev[days_ago <= w].groupby("userId")
        f[f"songs_{w}d"] = r["song"].sum()
        f[f"events_{w}d"] = r.size()
        f[f"active_days_{w}d"] = r["date"].nunique()
        f[f"thumbs_down_{w}d"] = r["thumbs_down"].sum()
        f[f"ads_{w}d"] = r["ad"].sum()
    f["songs_prev7d"] = ev[(days_ago > 7) & (days_ago <= 14)].groupby("userId")["song"].sum()
    f = f.fillna(0)
    obs_days = ((cutoff - g["registration"].min().clip(lower=LOG_START)).dt.total_seconds() / 86400).clip(lower=1)
    songs, events = g["song"].sum(), g.size()
    f["songs_per_day"] = songs / obs_days
    f["events_per_day"] = events / obs_days
    f["active_day_share"] = g["date"].nunique() / obs_days
    for col in ["thumbs_up", "thumbs_down", "ad", "playlist", "friend"]:
        f[f"{col}_per_song"] = g[col].sum() / (songs + 1)
    for col in ["error", "downgrade", "submit_downgrade", "upgrade", "help", "settings", "logout"]:
        f[f"{col}_per_event"] = g[col].sum() / events
    f["trend_7v7"] = f["songs_7d"] / (f["songs_prev7d"] + 1)
    f["week_vs_usual"] = (f["songs_7d"] / 7) / (f["songs_per_day"] + 0.01)
    f["days_since_last"] = (cutoff - g["time"].max()).dt.total_seconds() / 86400
    f["paid_share"] = g["paid"].mean()
    f["paid_now"] = g["paid"].last()
    f["tenure_days"] = (cutoff - g["registration"].min()).dt.total_seconds() / 86400
    return f


def build_timing_features(df, cutoff):
    """31 features on what happens just before leaving: last days, key events, sessions, gaps."""
    cutoff = pd.Timestamp(cutoff)
    ev = df[df["time"] < cutoff]
    days_ago = (cutoff - ev["time"]).dt.total_seconds() / 86400
    uid = ev["userId"]
    x = pd.DataFrame(index=ev.groupby("userId").size().index)

    r3 = ev[days_ago <= 3].groupby("userId")                         # very recent activity
    x["songs_3d"] = r3["song"].sum()
    x["active_days_3d"] = r3["date"].nunique()
    r14 = ev[days_ago <= 14].groupby("userId")                       # recent experience
    s14 = r14["song"].sum()
    for col in ["thumbs_down", "thumbs_up", "ad"]:
        x[f"{col}_rate_14d"] = r14[col].sum() / (s14 + 1)
    for col in ["error", "downgrade", "submit_downgrade", "help"]:
        x[f"{col}_14d"] = r14[col].sum()
    x["sessions_14d"] = r14["sessionId"].nunique()
    x["sessions_7d"] = ev[days_ago <= 7].groupby("userId")["sessionId"].nunique()
    counts = ["songs_3d", "active_days_3d", "error_14d", "downgrade_14d", "submit_downgrade_14d",
              "help_14d", "sessions_14d", "sessions_7d"]
    x[counts] = x[counts].fillna(0)

    for col in ["downgrade", "submit_downgrade", "upgrade", "thumbs_down", "error", "help", "settings", "ad"]:
        m = ev[col] == 1                                             # days since key events (99 = never)
        x[f"days_since_{col}"] = days_ago[m].groupby(uid[m]).min()
    x = x.fillna({c: 99 for c in x.columns if c.startswith("days_since_")})

    sess = ev.groupby(["userId", "sessionId"]).agg(start=("time", "min"), end=("time", "max"),
                                                   songs=("song", "sum"), n=("song", "size"))
    sess["minutes"] = (sess["end"] - sess["start"]).dt.total_seconds() / 60
    x["sess_songs_mean"] = sess.groupby("userId")["songs"].mean()
    x["sess_minutes_mean"] = sess.groupby("userId")["minutes"].mean()
    last = sess.sort_values("end").groupby(level="userId").tail(1).reset_index("sessionId")
    x["last_sess_songs"] = last["songs"]
    x["last_sess_events"] = last["n"]

    days = ev[["userId", "date"]].drop_duplicates().sort_values(["userId", "date"])
    days["gap"] = days.groupby("userId")["date"].diff().dt.days      # gaps between active days
    gg = days.groupby("userId")["gap"]
    x["gap_mean"], x["gap_max"], x["gap_last"] = gg.mean(), gg.max(), gg.last()
    since_last = (cutoff - ev.groupby("userId")["time"].max()).dt.total_seconds() / 86400
    x["absence_vs_usual_gap"] = since_last / (x["gap_mean"].fillna(7) + 1)

    pc = ev.groupby("userId")["paid"].diff().abs()                   # plan changes
    x["n_plan_changes"] = pc.groupby(uid).sum()
    chg = pc == 1
    x["days_since_plan_change"] = days_ago[chg].groupby(uid[chg]).min().reindex(x.index).fillna(99)
    lastday = ev.groupby("userId")["date"].transform("max") == ev["date"]
    ld = ev[lastday].groupby("userId")
    x["lastday_events"] = ld.size()
    x["lastday_bad_share"] = (ld["thumbs_down"].sum() + ld["ad"].sum() + ld["error"].sum()
                              + ld["downgrade"].sum()) / ld.size()
    return x


def build_features_v2(df, cutoff, timing=True):
    f = build_rate_features(df, cutoff)
    return f.join(build_timing_features(df, cutoff)) if timing else f


# ----------------------------------------------------------------------------- tables
def build_table(df, cutoffs, timing=True):
    """One row per (user, cutoff): days to cancel / downgrade + features. Targets are made later."""
    cancel, downs = event_times(df)
    parts = []
    for c in cutoffs:
        lab = label_frame(df, c, cancel, downs)
        feats = build_features_v2(df, c, timing)
        parts.append(lab.merge(feats, left_on="userId", right_index=True, how="inner"))
    return pd.concat(parts, ignore_index=True)


def build_test_table(df_test, timing=True):
    return build_features_v2(df_test, TEST_CUTOFF, timing).reset_index()


META = ["userId", "cutoff", "days_to_cancel", "days_to_down"]


def feature_cols(table):
    return [c for c in table.columns if c not in META]
