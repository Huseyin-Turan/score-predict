"""İleriye doğru (walk-forward) backtest ve skor ölçütleri.

Her `refit_days` günde bir model yalnızca o tarihten ÖNCEKİ maçlarla yeniden
eğitilir ve sonraki dönemin maçları tahmin edilir. Böylece gelecekten bilgi
sızmaz. Model olasılıkları, maç öncesi oranlardan çıkarılan piyasa
olasılıklarıyla aynı maçlar üzerinde karşılaştırılır.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .markets import outcome
from .model import GoalModel

RESULTS = ("home", "draw", "away")


def market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Oranları bahisçi marjından arındırılmış olasılıklara çevirir (orantısal yöntem)."""
    inv = 1 / df[["odds_h", "odds_d", "odds_a"]].to_numpy(dtype=float)
    p = inv / inv.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, columns=list(RESULTS), index=df.index)


def actual(df: pd.DataFrame) -> np.ndarray:
    """Gerçek sonuç: 0 ev sahibi, 1 beraberlik, 2 deplasman."""
    return np.select([df["hg"] > df["ag"], df["hg"] == df["ag"]], [0, 1], 2)


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """log loss, Brier, RPS (sıralı olasılık skoru) ve isabet; hepsinde düşük iyi (isabet hariç)."""
    p = np.clip(p, 1e-12, 1)
    onehot = np.eye(3)[y]
    cum = np.cumsum(p, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return {
        "log_loss": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "rps": float((cum ** 2).sum(axis=1).mean() / 2),
        "accuracy": float((p.argmax(axis=1) == y).mean()),
    }


ModelSpec = Callable[[], GoalModel] | tuple[Callable[[], GoalModel], int]


def walk_forward(df: pd.DataFrame, models: dict[str, ModelSpec], start: str | pd.Timestamp,
                 refit_days: int = 7, train_days: int = 3 * 365) -> pd.DataFrame:
    """Her maç için her modelin 1X2 olasılıklarını döndürür.

    models: {"isim": fabrika} veya {"isim": (fabrika, eğitim_günü)}.
    """
    df = df.sort_values("date").reset_index(drop=True)
    start = pd.Timestamp(start)
    specs = {k: (v if isinstance(v, tuple) else (v, train_days)) for k, v in models.items()}

    rows = []
    t = start
    end = df["date"].max()
    while t <= end:
        nxt = t + pd.Timedelta(days=refit_days)
        test = df[(df["date"] >= t) & (df["date"] < nxt)]
        if len(test):
            preds = {}
            for name, (factory, days) in specs.items():
                train = df[(df["date"] < t) & (df["date"] >= t - pd.Timedelta(days=days))]
                model = factory().fit(train, ref_date=t)
                preds[name] = [outcome(model.predict(r.home, r.away)) for r in test.itertuples()]
            for i, idx in enumerate(test.index):
                row = {"idx": idx}
                for name, ps in preds.items():
                    for k in RESULTS:
                        row[f"{name}_{k}"] = ps[i][k]
                rows.append(row)
        t = nxt

    out = pd.DataFrame(rows).set_index("idx")
    return df.loc[out.index].join(out)


def compare(pred: pd.DataFrame, models: list[str], with_market: bool = True) -> pd.DataFrame:
    """Aynı maç kümesinde modelleri (ve varsa piyasayı) karşılaştırır."""
    if with_market:
        pred = pred.dropna(subset=["odds_h", "odds_d", "odds_a"])
    y = actual(pred)
    table = {}
    for m in models:
        table[m] = metrics(pred[[f"{m}_{k}" for k in RESULTS]].to_numpy(), y)
    if with_market:
        table["piyasa (oranlar)"] = metrics(market_probs(pred).to_numpy(), y)
    res = pd.DataFrame(table).T
    res.insert(0, "maç", len(pred))
    return res
