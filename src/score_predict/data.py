"""Maç verisini okuma ve ortak bir biçime dönüştürme.

Ortak biçim (pandas DataFrame, tarihe göre sıralı):

    date    datetime64   maç tarihi
    home    str          ev sahibi takım
    away    str          deplasman takımı
    hg      int          ev sahibi gol
    ag      int          deplasman gol
    odds_h  float        ev sahibi kazanır oranı (yoksa NaN)
    odds_d  float        beraberlik oranı
    odds_a  float        deplasman kazanır oranı
    season  str          "2023-24" gibi sezon etiketi (Temmuz başlangıçlı)

Desteklenen girdi biçimleri:
  * Bu projenin ortak biçimi (data/*.csv)
  * football-data.co.uk CSV'leri (Date, HomeTeam, AwayTeam, FTHG, FTAG, B365H ...)
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# football-data.co.uk oran sütunları, tercih sırasına göre
_FD_ODDS = [("B365H", "B365D", "B365A"), ("AvgH", "AvgD", "AvgA"),
            ("BbAvH", "BbAvD", "BbAvA"), ("PSH", "PSD", "PSA")]


def season_label(date: pd.Timestamp) -> str:
    start = date.year if date.month >= 7 else date.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["home", "away", "hg", "ag"]).copy()
    df["hg"] = df["hg"].astype(int)
    df["ag"] = df["ag"].astype(int)
    for c in ("odds_h", "odds_d", "odds_a"):
        if c not in df:
            df[c] = float("nan")
    df["season"] = df["date"].map(season_label)
    cols = ["date", "home", "away", "hg", "ag", "odds_h", "odds_d", "odds_a", "season"]
    return df[cols].sort_values("date", kind="stable").reset_index(drop=True)


def from_football_data(raw: pd.DataFrame) -> pd.DataFrame:
    """football-data.co.uk tablosunu ortak biçime çevirir."""
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
        "home": raw["HomeTeam"], "away": raw["AwayTeam"],
        "hg": raw["FTHG"], "ag": raw["FTAG"],
    })
    for h, d, a in _FD_ODDS:
        if h in raw:
            out["odds_h"], out["odds_d"], out["odds_a"] = raw[h], raw[d], raw[a]
            break
    return _finish(out)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Biçimi otomatik tanıyarak bir CSV dosyasını okur."""
    raw = pd.read_csv(path, encoding_errors="replace")
    raw = raw.dropna(how="all")
    if "HomeTeam" in raw and "FTHG" in raw:
        return from_football_data(raw)
    if {"date", "home", "away", "hg", "ag"} <= set(raw.columns):
        raw["date"] = pd.to_datetime(raw["date"])
        return _finish(raw)
    raise ValueError(f"{path}: tanınmayan CSV biçimi")


def load_league(league: str) -> pd.DataFrame:
    """Projeyle gelen lig verisini yükler (ör. 'E0' Premier Lig, 'T1' Süper Lig)."""
    path = DATA_DIR / f"{league}.csv"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in DATA_DIR.glob("*.csv")))
        raise FileNotFoundError(f"'{league}' bulunamadı. Mevcut ligler: {known}")
    return load_csv(path)


def download_football_data(league: str, season_start: int) -> pd.DataFrame:
    """football-data.co.uk'den bir sezonu indirir.

    Örnek: download_football_data("T1", 2024) -> 2024-25 Süper Lig.
    """
    code = f"{season_start % 100:02d}{(season_start + 1) % 100:02d}"
    url = f"https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
    with urlopen(url, timeout=30) as resp:
        return from_football_data(pd.read_csv(resp, encoding_errors="replace").dropna(how="all"))
