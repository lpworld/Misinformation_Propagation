from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


SEED_COLS: tuple[str, ...] = (
    "id_str",
    "rawContent",
    "epoch",
    "replyCount",
    "retweetCount",
    "likeCount",
    "quoteCount",
    "is_reply",
    "is_quote",
    "is_original",
    "link_urls",
    "user_id_str",
    "user_followersCount",
    "user_friendsCount",
    "user_statusesCount",
    "user_favouritesCount",
    "user_listedCount",
    "user_blue",
)


def sample_seeds(
    df: pd.DataFrame,
    n: int,
    *,
    seed: int = 1337,
    originals_only: bool = False,
) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")

    pool = df
    if originals_only and "is_original" in df.columns:
        pool = df[df["is_original"].fillna(False).astype(bool)]
    if len(pool) == 0:
        raise ValueError("seed pool is empty")

    cols = [c for c in SEED_COLS if c in pool.columns]
    seeds = pool[cols].sample(
        n=min(n, len(pool)), random_state=seed, replace=(len(pool) < n)
    ).reset_index(drop=True)
    logger.info(
        "sampled %d seeds from a pool of %d tweets (originals_only=%s)",
        len(seeds), len(pool), originals_only,
    )
    return seeds


__all__ = ["SEED_COLS", "sample_seeds"]
