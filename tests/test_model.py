import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from score_predict import DixonColes, RatioPoisson, load_league, score_matrix
from score_predict.backtest import market_probs, metrics, walk_forward
from score_predict.markets import btts, outcome, over_under
from score_predict.model import _Data


def simulate(seed=0, n=16, rounds=6, mu=0.1, home=0.25, rho=-0.1):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.3, n); A -= A.mean()
    D = rng.normal(0, 0.3, n); D -= D.mean()
    rows = []
    start = pd.Timestamp("2024-01-01")
    for r in range(rounds):
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                m = score_matrix(np.exp(mu + home + A[i] + D[j]), np.exp(mu + A[j] + D[i]), rho)
                k = rng.choice(m.size, p=m.ravel())
                rows.append((start + pd.Timedelta(days=r), f"t{i:02d}", f"t{j:02d}", *divmod(k, m.shape[1])))
    df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    return df, A, D


def test_score_matrix_sums_to_one():
    for rho in (0, -0.1, 0.1):
        m = score_matrix(1.6, 1.1, rho)
        assert m.sum() == pytest.approx(1)
        assert (m >= 0).all()


def test_markets_consistent():
    m = score_matrix(1.5, 1.2, -0.05)
    r = outcome(m)
    assert sum(r.values()) == pytest.approx(1)
    for v in over_under(m).values():
        assert v["over"] + v["under"] == pytest.approx(1)
    assert btts(m)["yes"] + btts(m)["no"] == pytest.approx(1)


def test_recovers_simulated_parameters():
    df, A, D = simulate()
    m = DixonColes(xi=0, l2=0).fit(df)
    assert m.home_adv_ == pytest.approx(0.25, abs=0.07)
    assert m.rho == pytest.approx(-0.1, abs=0.08)
    order = [int(t[1:]) for t in m.teams_]
    assert np.corrcoef(m.attack_, A[order])[0, 1] > 0.9
    assert np.corrcoef(m.defence_, D[order])[0, 1] > 0.9


def test_gradient_matches_numerical():
    df, _, _ = simulate(rounds=2)
    teams = sorted(set(df.home) | set(df.away))
    ix = {t: i for i, t in enumerate(teams)}
    d = _Data(df.home.map(ix).values, df.away.map(ix).values, df.hg.values * 1.0,
              df.ag.values * 1.0, np.linspace(0.5, 1, len(df)), len(teams))
    model = DixonColes(l2=2.0)
    rng = np.random.default_rng(2)
    model.prior_a_, model.prior_d_ = rng.normal(0, 0.1, len(teams)), rng.normal(0, 0.1, len(teams))
    p = np.random.default_rng(1).normal(0, 0.2, 3 + 2 * len(teams))
    p[2] = 0.05
    err = check_grad(lambda q: model._objective(q, d)[0], lambda q: model._objective(q, d)[1], p)
    assert err < 1e-3


def test_stronger_team_is_favourite():
    df, A, D = simulate(seed=3)
    m = DixonColes(xi=0, l2=0).fit(df)
    net = A - D
    best, worst = f"t{net.argmax():02d}", f"t{net.argmin():02d}"
    r = outcome(m.predict(best, worst))
    assert r["home"] > 0.6


def test_unknown_team_gets_weak_prior():
    df, _, _ = simulate()
    m = DixonColes().fit(df)
    lam, nu = m.expected_goals("t00", "Yeni Takım")
    assert lam > 0 and nu > 0


def test_ratio_baseline_runs():
    df, _, _ = simulate()
    r = outcome(RatioPoisson().fit(df).predict("t00", "t01"))
    assert sum(r.values()) == pytest.approx(1)


def test_metrics_perfect_and_uniform():
    y = np.array([0, 1, 2])
    perfect = metrics(np.eye(3)[y], y)
    assert perfect["brier"] == pytest.approx(0) and perfect["accuracy"] == 1
    uni = metrics(np.full((3, 3), 1 / 3), y)
    assert uni["log_loss"] == pytest.approx(np.log(3))


def test_market_probs_remove_margin():
    df = pd.DataFrame({"odds_h": [2.0], "odds_d": [3.4], "odds_a": [3.8]})
    assert market_probs(df).sum(axis=1).iloc[0] == pytest.approx(1)


def test_walk_forward_has_no_lookahead():
    df = load_league("E0")
    df = df[(df.date >= "2022-07-01") & (df.date < "2023-10-01")]
    seen = []

    class Spy(RatioPoisson):
        def fit(self, train, ref_date=None):
            seen.append((train["date"].max(), pd.Timestamp(ref_date)))
            return super().fit(train)

    walk_forward(df, {"spy": Spy}, start="2023-08-01", refit_days=7)
    assert seen and all(last < ref for last, ref in seen)


def test_newcomer_is_pulled_to_prior():
    df = load_league("E0")
    df = df[(df.date >= "2023-07-01") & (df.date < "2026-09-01")]
    m = DixonColes().fit(df, ref_date="2026-09-01")
    assert "Hull" in m.newcomers_
    r = m.ratings().set_index("team")
    assert r.loc["Hull", "net"] < r.loc["Arsenal", "net"]
    assert r.loc["Hull", "matches"] == 2
