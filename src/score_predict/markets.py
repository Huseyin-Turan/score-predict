"""Skor matrisinden bahis pazarı olasılıkları."""

from __future__ import annotations

import numpy as np


def outcome(m: np.ndarray) -> dict[str, float]:
    """1X2: ev sahibi / beraberlik / deplasman."""
    return {"home": float(np.tril(m, -1).sum()),
            "draw": float(np.trace(m)),
            "away": float(np.triu(m, 1).sum())}


def over_under(m: np.ndarray, lines=(0.5, 1.5, 2.5, 3.5, 4.5)) -> dict[float, dict[str, float]]:
    n = m.shape[0]
    total = np.add.outer(np.arange(n), np.arange(n))
    return {ln: {"over": float(m[total > ln].sum()), "under": float(m[total < ln].sum())}
            for ln in lines}


def btts(m: np.ndarray) -> dict[str, float]:
    """Karşılıklı gol (KG var / yok)."""
    yes = float(m[1:, 1:].sum())
    return {"yes": yes, "no": 1 - yes}


def top_scores(m: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    flat = np.argsort(m, axis=None)[::-1][:k]
    return [(f"{i}-{j}", float(m[i, j])) for i, j in zip(*np.unravel_index(flat, m.shape))]


def summary(m: np.ndarray) -> dict:
    return {"1x2": outcome(m), "over_under": over_under(m), "btts": btts(m),
            "top_scores": top_scores(m)}
