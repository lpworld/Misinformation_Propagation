from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


USER_COLS: tuple[str, ...] = (
    "user_id_str",
    "user_followersCount",
    "user_friendsCount",
    "user_statusesCount",
    "user_favouritesCount",
    "user_listedCount",
    "user_blue",
)


def _follower_strata(s: pd.Series, n_strata: int = 5) -> np.ndarray:
    s_num = pd.to_numeric(s, errors="coerce").fillna(0.0)
    try:
        codes = pd.qcut(s_num, q=n_strata, labels=False, duplicates="drop")
        codes = codes.fillna(0).astype(int).to_numpy()
        if len(np.unique(codes)) >= 2:
            return codes
    except ValueError:
        pass
    ranks = s_num.rank(method="first", pct=True).to_numpy()
    return np.clip((ranks * n_strata).astype(int), 0, n_strata - 1)


def sample_users(
    df: pd.DataFrame,
    n: int,
    *,
    seed: int = 1337,
    n_follower_strata: int = 5,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")
    if "user_id_str" not in df.columns:
        raise ValueError("expected 'user_id_str' column in df")

    users = df.drop_duplicates(subset=["user_id_str"], keep="first")
    users = users[list(USER_COLS)].copy().reset_index(drop=True)
    if len(users) == 0:
        raise ValueError("no users found in df after dedup")

    users["_blue"] = users["user_blue"].fillna(False).astype(bool).astype(int)
    users["_fstratum"] = _follower_strata(users["user_followersCount"], n_follower_strata)
    users["_cell"] = users["_fstratum"].astype(str) + "_" + users["_blue"].astype(str)

    rng = np.random.default_rng(seed)
    cells = users["_cell"].unique()
    n_cells = len(cells)
    base = n // n_cells
    rem = n - base * n_cells

    sampled_idx: list[int] = []
    cells_sorted = sorted(cells)
    for i, cell in enumerate(cells_sorted):
        cell_idx = users.index[users["_cell"] == cell].to_numpy()
        alloc = base + (1 if i < rem else 0)
        if alloc <= 0:
            continue
        replace = len(cell_idx) < alloc
        chosen = rng.choice(cell_idx, size=alloc, replace=replace)
        sampled_idx.extend(chosen.tolist())

    out = users.iloc[sampled_idx].drop(columns=["_blue", "_fstratum", "_cell"])
    out = out.reset_index(drop=True)
    logger.info(
        "sampled %d users from %d distinct authors across %d strata cells",
        len(out), len(users), n_cells,
    )
    return out


__all__ = ["USER_COLS", "sample_users"]
