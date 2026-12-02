"""Event loading, churn labels and per-user features (all computed before a cutoff)."""
import pandas as pd

LOG_START = pd.Timestamp("2018-10-01")

FLAGS = {
    "song": "NextSong",
    "thumbs_up": "Thumbs Up",
    "thumbs_down": "Thumbs Down",
    "ad": "Roll Advert",
    "error": "Error",
    "add_friend": "Add Friend",
    "playlist": "Add to Playlist",
    "downgrade_page": "Downgrade",
    "submit_downgrade": "Submit Downgrade",
    "upgrade_page": "Upgrade",
    "submit_upgrade": "Submit Upgrade",
    "help": "Help",
    "settings": "Settings",
    "logout": "Logout",
}

# features that grow with the amount of history observed (Trial 6): excluded from the model
HISTORY_DEPENDENT = [
    "song", "thumbs_up", "thumbs_down", "ad", "error", "add_friend", "playlist",
    "downgrade_page", "submit_downgrade", "upgrade_page", "submit_upgrade", "help", "settings", "logout",
    "n_events", "n_sessions", "active_days", "listen_hours",
    "days_since_first", "obs_days", "n_plan_changes", "sess_minutes_max",
]


def load_events(path, logged_in_only=False):
    """Load the event log with only the columns we need, plus 0/1 flags per page type."""
    cols = ["userId", "time", "page", "level", "sessionId", "length", "registration", "auth"]
    df = pd.read_parquet(path, columns=cols)
    if logged_in_only:
        df = df[df["auth"] == "Logged In"]

    df["userId"] = df["userId"].astype("int64")
    for name, page in FLAGS.items():
        df[name] = (df["page"] == page).astype("int8")
    df["cancel"] = (df["page"] == "Cancellation Confirmation").astype("int8")  # label only, not a feature
    df["paid"] = (df["level"] == "paid").astype("int8")
    df["date"] = df["time"].dt.normalize()
    df["listen_s"] = df["length"].fillna(0).astype("float32")

    df = df.drop(columns=["page", "level", "length", "auth"])
    # sort so each user's events are in time order (needed to count plan changes)
    return df.sort_values(["userId", "time"]).reset_index(drop=True)


def make_labels(df, cutoff, horizon_days=10):
    """Users still subscribed at the cutoff; target = 1 if they cancel within horizon_days after it."""
    cutoff = pd.Timestamp(cutoff)
    window_end = cutoff + pd.Timedelta(days=horizon_days)

    users_before = df.loc[df["time"] < cutoff, "userId"].unique()
    labels = pd.DataFrame(index=pd.Index(users_before, name="userId"))

    cancel_time = df.loc[df["cancel"] == 1].groupby("userId")["time"].min()
    labels["cancel_time"] = cancel_time.reindex(labels.index)

    still_customer = labels["cancel_time"].isna() | (labels["cancel_time"] >= cutoff)
    labels = labels[still_customer]

    labels["target"] = (labels["cancel_time"] < window_end).astype(int)
    labels["cutoff"] = cutoff
    return labels.drop(columns="cancel_time").reset_index()


def build_features(df, cutoff):
    """One row per user, using only events strictly before the cutoff."""
    cutoff = pd.Timestamp(cutoff)
    ev = df[df["time"] < cutoff]
    days_ago = (cutoff - ev["time"]).dt.total_seconds() / 86400
    g = ev.groupby("userId")

    # totals
    feats = g[list(FLAGS)].sum()
    feats["n_events"] = g.size()
    feats["n_sessions"] = g["sessionId"].nunique()
    feats["active_days"] = g["date"].nunique()
    feats["listen_hours"] = g["listen_s"].sum() / 3600

    # plan
    feats["paid_share"] = g["paid"].mean()
    last_idx = g["time"].idxmax()
    feats["paid_now"] = pd.Series(ev.loc[last_idx.values, "paid"].values, index=last_idx.index)

    # recency and tenure
    feats["days_since_last"] = (cutoff - g["time"].max()).dt.total_seconds() / 86400
    feats["days_since_first"] = (cutoff - g["time"].min()).dt.total_seconds() / 86400
    registration = g["registration"].min()
    feats["tenure_days"] = (cutoff - registration).dt.total_seconds() / 86400
    obs_start = registration.clip(lower=LOG_START)
    feats["obs_days"] = ((cutoff - obs_start).dt.total_seconds() / 86400).clip(lower=1)

    # recent windows
    window_cols = []
    for w in [7, 14]:
        gr = ev[days_ago <= w].groupby("userId")
        feats[f"songs_{w}d"] = gr["song"].sum()
        feats[f"events_{w}d"] = gr.size()
        feats[f"active_days_{w}d"] = gr["date"].nunique()
        feats[f"thumbs_down_{w}d"] = gr["thumbs_down"].sum()
        feats[f"ads_{w}d"] = gr["ad"].sum()
        window_cols += [f"songs_{w}d", f"events_{w}d", f"active_days_{w}d",
                        f"thumbs_down_{w}d", f"ads_{w}d"]
    feats["songs_prev7d"] = ev[(days_ago > 7) & (days_ago <= 14)].groupby("userId")["song"].sum()
    window_cols.append("songs_prev7d")
    feats[window_cols] = feats[window_cols].fillna(0)

    # rates and trends
    songs = feats["song"] + 1
    feats["songs_per_day"] = feats["song"] / feats["obs_days"]
    feats["events_per_day"] = feats["n_events"] / feats["obs_days"]
    feats["active_day_share"] = feats["active_days"] / feats["obs_days"]
    feats["thumbs_down_rate"] = feats["thumbs_down"] / songs
    feats["thumbs_up_rate"] = feats["thumbs_up"] / songs
    feats["ad_rate"] = feats["ad"] / songs
    feats["error_rate"] = feats["error"] / feats["n_events"]
    feats["song_trend_7v7"] = feats["songs_7d"] / (feats["songs_prev7d"] + 1)
    feats["songs_7d_vs_avg"] = (feats["songs_7d"] / 7) / (feats["songs_per_day"] + 0.01)

    return feats

def build_extra_features(df, cutoff):
    """Trial 5 features: very recent activity, recent rates, time since key events, sessions, plan changes."""
    cutoff = pd.Timestamp(cutoff)
    ev = df[df["time"] < cutoff]
    days_ago = (cutoff - ev["time"]).dt.total_seconds() / 86400
    extra = pd.DataFrame(index=ev.groupby("userId").size().index)

    # very recent activity: last 3 days
    gr3 = ev[days_ago <= 3].groupby("userId")
    extra["songs_3d"] = gr3["song"].sum()
    extra["events_3d"] = gr3.size()
    extra["active_days_3d"] = gr3["date"].nunique()

    # recent behaviour: last 14 days
    gr14 = ev[days_ago <= 14].groupby("userId")
    songs_14d = gr14["song"].sum()
    extra["thumbs_up_rate_14d"] = gr14["thumbs_up"].sum() / (songs_14d + 1)
    extra["thumbs_down_rate_14d"] = gr14["thumbs_down"].sum() / (songs_14d + 1)
    extra["ad_rate_14d"] = gr14["ad"].sum() / (songs_14d + 1)
    extra["errors_14d"] = gr14["error"].sum()
    extra["downgrade_page_14d"] = gr14["downgrade_page"].sum()
    extra["help_14d"] = gr14["help"].sum()

    count_cols = ["songs_3d", "events_3d", "active_days_3d", "errors_14d", "downgrade_page_14d", "help_14d"]
    extra[count_cols] = extra[count_cols].fillna(0)
    # rates stay NaN for users with no activity in 14 days: LightGBM handles missing values itself

    # time since key events (NaN = never happened)
    for col in ["downgrade_page", "submit_downgrade", "upgrade_page", "thumbs_down", "error", "help"]:
        happened = ev[col] == 1
        extra[f"days_since_{col}"] = days_ago[happened].groupby(ev.loc[happened, "userId"]).min()

    # sessions
    sess = ev.groupby(["userId", "sessionId"]).agg(
        songs=("song", "sum"), start=("time", "min"), end=("time", "max"))
    sess["minutes"] = (sess["end"] - sess["start"]).dt.total_seconds() / 60
    gs = sess.groupby("userId")
    extra["sess_songs_mean"] = gs["songs"].mean()
    extra["sess_minutes_mean"] = gs["minutes"].mean()
    extra["sess_minutes_max"] = gs["minutes"].max()

    # plan changes (free <-> paid), counted in time order
    plan_change = ev.groupby("userId")["paid"].diff().abs()
    extra["n_plan_changes"] = plan_change.groupby(ev["userId"]).sum()

    return extra


def build_all_features(df, cutoff, extra=False):
    """Base features, plus the Trial 5 features if extra=True."""
    feats = build_features(df, cutoff)
    if extra:
        feats = feats.join(build_extra_features(df, cutoff))
    return feats

def build_training_set(df, cutoffs, horizon_days=10, extra=False):
    """Labels + features for each cutoff, stacked into one table."""
    parts = []
    for cutoff in cutoffs:
        labels = make_labels(df, cutoff, horizon_days)
        feats = build_all_features(df, cutoff, extra=extra)
        parts.append(labels.merge(feats, left_on="userId", right_index=True, how="inner"))
        print(f"{pd.Timestamp(cutoff).date()}: {len(parts[-1])} rows, "
              f"churn rate {parts[-1]['target'].mean():.1%}")
    return pd.concat(parts, ignore_index=True)