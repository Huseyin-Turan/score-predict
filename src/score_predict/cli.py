"""Komut satırı arayüzü.

    score-predict predict T1 Galatasaray Fenerbahce
    score-predict ratings E0
    score-predict backtest T1 --start 2020-07-01
    score-predict teams T1
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .backtest import compare, walk_forward
from .data import load_csv, load_league
from .markets import summary
from .model import DixonColes, RatioPoisson


def _load(args) -> pd.DataFrame:
    return load_csv(args.csv) if args.csv else load_league(args.league)


def _recent(df: pd.DataFrame, days: int, until=None) -> pd.DataFrame:
    until = pd.Timestamp(until) if until else df["date"].max() + pd.Timedelta(days=1)
    return df[(df["date"] < until) & (df["date"] >= until - pd.Timedelta(days=days))]


def _resolve(team: str, teams: list[str]) -> str:
    if team in teams:
        return team
    hits = [t for t in teams if t.lower().startswith(team.lower())]
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"Takım bulunamadı: '{team}'. Seçenekler: {', '.join(sorted(teams))}")


def pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def cmd_predict(args):
    df = _load(args)
    train = _recent(df, args.train_days, args.date)
    model = DixonColes(xi=args.xi, l2=args.l2).fit(train, ref_date=args.date)
    teams = sorted(set(train["home"]) | set(train["away"]))
    home, away = _resolve(args.home, teams), _resolve(args.away, teams)
    lam, nu = model.expected_goals(home, away)
    s = summary(model.predict(home, away))

    print(f"\n{home} - {away}   (veri: {train['date'].max():%d.%m.%Y} tarihine kadar)")
    print(f"Beklenen gol: {lam:.2f} - {nu:.2f}\n")
    r = s["1x2"]
    print(f"  1 (ev)    {pct(r['home'])}   adil oran {1 / r['home']:.2f}")
    print(f"  X         {pct(r['draw'])}   adil oran {1 / r['draw']:.2f}")
    print(f"  2 (dep)   {pct(r['away'])}   adil oran {1 / r['away']:.2f}\n")
    for ln, v in s["over_under"].items():
        print(f"  {ln} üst {pct(v['over'])}   alt {pct(v['under'])}")
    print(f"\n  KG var    {pct(s['btts']['yes'])}   KG yok {pct(s['btts']['no'])}")
    print("\n  En olası skorlar: " + ", ".join(f"{k} ({pct(v).strip()})" for k, v in s["top_scores"]))


def cmd_ratings(args):
    df = _load(args)
    train = _recent(df, args.train_days, args.date)
    model = DixonColes(xi=args.xi, l2=args.l2).fit(train, ref_date=args.date)
    r = model.ratings()
    current = train[train["season"] == train["season"].iloc[-1]]
    r = r[r["team"].isin(set(current["home"]) | set(current["away"]))].reset_index(drop=True)
    r.index += 1
    r["team"] = [t + (" *" if t in model.newcomers_ else "") for t in r["team"]]
    print(f"{current['season'].iloc[0]} sezonu takımları   ev avantajı (log): {model.home_adv_:.3f}   rho: {model.rho:.3f}")
    print("hücum > 0: ortalamadan çok gol atar | savunma < 0: ortalamadan az gol yer | * yeni gelen takım\n")
    print(r.to_string(index=True, float_format=lambda x: f"{x:+.3f}"))


def cmd_backtest(args):
    df = _load(args)
    models = {
        "dixon_coles": lambda: DixonColes(xi=args.xi, l2=args.l2),
        "poisson (rho yok)": lambda: DixonColes(xi=args.xi, l2=args.l2, use_rho=False),
        "oran yöntemi": (RatioPoisson, 365),
    }
    print(f"Backtest: {args.start} sonrası, her {args.refit_days} günde yeniden eğitim...", file=sys.stderr)
    pred = walk_forward(df, models, start=args.start, refit_days=args.refit_days,
                        train_days=args.train_days)
    pd.set_option("display.width", 160)
    print("\nTüm dönem (düşük log loss / Brier / RPS daha iyi):")
    print(compare(pred, list(models)).round(4).to_string())
    print("\nSezon bazında log loss:")
    rows = {s: compare(g, list(models))["log_loss"] for s, g in pred.groupby("season")}
    print(pd.DataFrame(rows).T.round(4).to_string())
    if args.out:
        pred.to_csv(args.out, index=False)
        print(f"\nMaç bazında tahminler: {args.out}")


def cmd_teams(args):
    df = _load(args)
    last = df[df["season"] == df["season"].iloc[-1]]
    print(f"{last['season'].iloc[0]} sezonu takımları:")
    print(", ".join(sorted(set(last["home"]) | set(last["away"]))))


def _force_utf8_output() -> None:
    """Windows consoles/pipes default to cp1252, which cannot encode Turkish characters."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8")


def main(argv=None):
    _force_utf8_output()
    p = argparse.ArgumentParser(prog="score-predict", description="Dixon-Coles futbol tahmin modeli")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("league", nargs="?", default="T1", help="Lig kodu: T1 (Süper Lig), E0 (Premier Lig)")
        sp.add_argument("--csv", help="Kendi CSV dosyan (football-data.co.uk biçimi de olur)")
        sp.add_argument("--xi", type=float, default=0.002, help="Zaman azalma katsayısı (gün başına)")
        sp.add_argument("--l2", type=float, default=5.0, help="Ortalamaya çekme cezası")
        sp.add_argument("--train-days", type=int, default=3 * 365, help="Eğitim penceresi (gün)")

    sp = sub.add_parser("predict", help="Bir maçı tahmin et")
    common(sp)
    sp.add_argument("home")
    sp.add_argument("away")
    sp.add_argument("--date", help="Bu tarihten önceki verilerle tahmin et (YYYY-AA-GG)")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("ratings", help="Takım güç sıralaması")
    common(sp)
    sp.add_argument("--date")
    sp.set_defaults(func=cmd_ratings)

    sp = sub.add_parser("backtest", help="Geçmiş üzerinde test ve piyasa karşılaştırması")
    common(sp)
    sp.add_argument("--start", default="2020-07-01")
    sp.add_argument("--refit-days", type=int, default=7)
    sp.add_argument("--out", help="Maç bazında tahminleri CSV'ye yaz")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("teams", help="Son sezonun takımlarını listele")
    common(sp)
    sp.set_defaults(func=cmd_teams)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
