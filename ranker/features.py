from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


CONTINUOUS_FEATURES: tuple[str, ...] = (
    "log_followers",
    "log_friends",
    "log_statuses",
    "log_favourites",
    "log_listed",
    "log_clout",
    "log_favs_per_status",
    "log_statuses_per_day",
    "log_account_age_days",
    "log_text_length",
    "hour_sin",
    "hour_cos",
    "weekhour_sin",
    "weekhour_cos",
)
BINARY_FEATURES: tuple[str, ...] = (
    "user_blue",
    "is_reply",
    "is_quote",
    "has_url",
)
FEATURE_NAMES: tuple[str, ...] = CONTINUOUS_FEATURES + BINARY_FEATURES

TARGET_COUNT_COLS: dict[str, str] = {
    "reply": "replyCount",
    "retweet": "retweetCount",
    "like": "likeCount",
    "quote": "quoteCount",
}


def _safe_log1p(s: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(s, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    return np.log1p(arr).astype(np.float32)


def _epoch_seconds(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy().astype(np.float64)


def _user_created_epoch(df: pd.DataFrame) -> np.ndarray:
    if "user_created_at" not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    s = pd.to_datetime(df["user_created_at"], utc=True, errors="coerce")
    secs = (s.astype("int64", copy=False) // 1_000_000_000).astype(np.float64)
    secs = np.where(np.isfinite(secs) & (secs > 0), secs, 0.0)
    return secs


def extract_features(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    out = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)

    followers = pd.to_numeric(df["user_followersCount"], errors="coerce").fillna(0.0).to_numpy()
    friends = pd.to_numeric(df["user_friendsCount"], errors="coerce").fillna(0.0).to_numpy()
    statuses = pd.to_numeric(df["user_statusesCount"], errors="coerce").fillna(0.0).to_numpy()
    favourites = pd.to_numeric(df["user_favouritesCount"], errors="coerce").fillna(0.0).to_numpy()
    listed = pd.to_numeric(df["user_listedCount"], errors="coerce").fillna(0.0).to_numpy()

    out[:, 0] = np.log1p(followers).astype(np.float32)
    out[:, 1] = np.log1p(friends).astype(np.float32)
    out[:, 2] = np.log1p(statuses).astype(np.float32)
    out[:, 3] = np.log1p(favourites).astype(np.float32)
    out[:, 4] = np.log1p(listed).astype(np.float32)

    out[:, 5] = np.log((followers + 1.0) / (friends + 1.0)).astype(np.float32)

    out[:, 6] = np.log1p(favourites / np.maximum(statuses, 1.0)).astype(np.float32)

    tweet_epoch = _epoch_seconds(df["epoch"])
    user_epoch = _user_created_epoch(df)
    age_seconds = np.maximum(tweet_epoch - user_epoch, 0.0)
    age_days = age_seconds / 86400.0
    out[:, 7] = np.log1p(statuses / np.maximum(age_days, 1.0)).astype(np.float32)
    out[:, 8] = np.log1p(age_days).astype(np.float32)

    text_len = df["rawContent"].fillna("").astype(str).str.len()
    out[:, 9] = np.log1p(text_len.to_numpy()).astype(np.float32)

    hour = (tweet_epoch / 3600.0) % 24.0
    out[:, 10] = np.sin(2 * np.pi * hour / 24.0).astype(np.float32)
    out[:, 11] = np.cos(2 * np.pi * hour / 24.0).astype(np.float32)
    weekhour = (tweet_epoch / 3600.0) % (24.0 * 7.0)
    out[:, 12] = np.sin(2 * np.pi * weekhour / 168.0).astype(np.float32)
    out[:, 13] = np.cos(2 * np.pi * weekhour / 168.0).astype(np.float32)

    bbase = len(CONTINUOUS_FEATURES)
    out[:, bbase + 0] = df["user_blue"].fillna(False).astype(bool).astype(np.float32)
    out[:, bbase + 1] = df["is_reply"].fillna(False).astype(bool).astype(np.float32)
    out[:, bbase + 2] = df["is_quote"].fillna(False).astype(bool).astype(np.float32)
    out[:, bbase + 3] = (df["link_urls"].map(len) > 0).astype(np.float32)

    return out


def extract_targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        name: (pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy() > 0).astype(np.float32)
        for name, col in TARGET_COUNT_COLS.items()
    }


@dataclass
class FeatureScaler:

    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    n_continuous: int = len(CONTINUOUS_FEATURES)

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        cont = X[:, : self.n_continuous]
        self.mean = cont.mean(axis=0).astype(np.float32)
        self.std = np.maximum(cont.std(axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureScaler must be fit before transform")
        out = X.copy()
        out[:, : self.n_continuous] = (out[:, : self.n_continuous] - self.mean) / self.std
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


__all__ = [
    "BINARY_FEATURES",
    "CONTINUOUS_FEATURES",
    "FEATURE_NAMES",
    "TARGET_COUNT_COLS",
    "FeatureScaler",
    "extract_features",
    "extract_targets",
]
