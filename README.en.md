# score-predict

[Türkçe](README.md) | **English**

A Python model based on **Dixon-Coles** that predicts the score probabilities of football matches.
For a given match it produces 1X2, over/under, both-teams-to-score and exact-score probabilities.
To check whether the model actually works, it runs a backtest on past matches and compares it
against the betting market.

The project ships with **Turkish Süper Lig (T1)** and **English Premier League (E0)** data:
matches played from 2015-16 up to 31 August 2026, plus pre-match odds.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                               # 11 tests
```

## Usage

```bash
score-predict predict T1 Galatasaray Fenerbahce     # single match prediction (a name prefix is enough: "Fener")
score-predict ratings T1                            # team strength ranking
score-predict backtest E0                           # test from 2020 to today + market comparison
score-predict teams T1                              # team names of the latest season
score-predict predict E0 Arsenal Chelsea --date 2025-03-01   # as of a past date
score-predict backtest --csv my_league.csv          # with your own data (football-data.co.uk format works)
```

The command-line output is in Turkish. Example output:

```
Galatasaray - Fenerbahce   (veri: 31.08.2026 tarihine kadar)
Beklenen gol: 2.16 - 1.45

  1 (ev)     52.7%   adil oran 1.90
  X          22.6%   adil oran 4.43
  2 (dep)    24.7%   adil oran 4.05
  2.5 üst  70.0%   alt  30.0%
  KG var     68.8%   KG yok  31.2%
  En olası skorlar: 1-1 (9.4%), 2-1 (9.1%), 2-2 (6.6%), 3-1 (6.6%), 2-0 (6.3%)
```

(`Beklenen gol` = expected goals, `ev`/`dep` = home/away, `adil oran` = fair odds,
`üst`/`alt` = over/under, `KG var/yok` = both teams to score yes/no, `En olası skorlar` = most likely scores.)

From Python:

```python
from score_predict import DixonColes, load_league, summary

df = load_league("T1")
model = DixonColes().fit(df[df.date >= "2023-09-01"])
print(summary(model.predict("Besiktas", "Trabzonspor"))["1x2"])
print(model.ratings().head())
```

## Model

Each team has an **attack** and a **defence** parameter:

```
log λ = μ + home_adv + attack[home] + defence[away]    home team's expected goals
log ν = μ +            attack[away] + defence[home]    away team's expected goals
```

Goals follow a Poisson distribution. On top of that there are four extra pieces:

| Piece | What it does | Parameter |
|---|---|---|
| Maximum likelihood | All team strengths are estimated jointly; strength of opposition is taken into account | — |
| Low-score correction | Adjusts the probabilities of 0-0, 1-0, 0-1, 1-1 (Dixon & Coles 1997) | `rho` (learned from data) |
| Time weighting | Older matches count exponentially less; a match from 1 year ago ≈ half weight | `xi = 0.002` |
| Shrinkage | Keeps teams with few matches from taking extreme values | `l2 = 5` |
| Newcomer prior | Newly promoted teams are pulled towards a "typical promoted team" rather than the average | `newcomer_prior = (-0.2, 0.15)` |

Optimisation uses L-BFGS-B with an analytic gradient; fitting one league takes ~20 ms.

`xi` and `l2` were tuned on 2018-2020 matches, **before** the test period, so the results
below are not optimistic. The newcomer prior comes from promoted teams' first-season averages
(E0: attack -0.26 / defence +0.18; T1: -0.12 / +0.07). Because these values were computed over
all seasons, there is a very small leak of information into the test period.

## Results

From 2020-07-01 onwards the model was retrained every week using only the matches up to that day,
then predicted the following week's matches (`score-predict backtest`). All values are for 1X2;
lower log loss, Brier and RPS are better. "Market" is the probability derived from pre-match odds
with the bookmaker margin removed.

**Premier League (2,366 matches)**

| Model | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| Dixon-Coles | 0.9839 | 0.5856 | 0.2036 | 52.96% |
| Poisson (no rho) | 0.9837 | 0.5855 | 0.2036 | 52.96% |
| Classic ratio method | 1.0217 | 0.6051 | 0.2127 | 51.73% |
| **Market** | **0.9670** | **0.5744** | **0.1981** | **54.65%** |

**Süper Lig (2,185 matches)**

| Model | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| Dixon-Coles | 1.0043 | 0.6002 | 0.2050 | 51.12% |
| Poisson (no rho) | 1.0055 | 0.6006 | 0.2051 | 51.17% |
| Classic ratio method | 1.0367 | 0.6161 | 0.2123 | 50.53% |
| **Market** | **0.9793** | **0.5824** | **0.1972** | **53.18%** |

Takeaways:

- Joint estimation + time weighting + shrinkage lowers log loss by ~0.035 in both leagues
  compared with the classic ratio method. Most of the improvement comes from here.
- The `rho` correction adds almost nothing to 1X2 prediction. Its real effect shows up in
  exact-score and draw probabilities.
- The market is still ~0.02 log loss ahead. That is expected: odds contain information the model
  does not see, such as injuries, line-ups and managerial changes. A model that uses only scores
  will not beat the market. Using this model for betting will lose money.

## Project structure

```
src/score_predict/
  data.py       data loading; football-data.co.uk format + download function
  model.py      DixonColes, RatioPoisson (baseline), score_matrix
  markets.py    1X2 / over-under / BTTS / exact score from the score matrix
  backtest.py   walk-forward test, log loss / Brier / RPS, market probabilities
  cli.py        the `score-predict` command
tests/          pytest: gradient check, parameter recovery by simulation,
                no-lookahead test, market consistency
data/           E0.csv, T1.csv
results/        backtest outputs
```

## Data

The files in `data/` come from the
[xgabora/Club-Football-Match-Data-2000-2025](https://github.com/xgabora/Club-Football-Match-Data-2000-2025)
dataset, which compiles football-data.co.uk data. To download current data directly from
football-data.co.uk:

```python
from score_predict.data import download_football_data
df = download_football_data("T1", 2026)   # 2026-27 Süper Lig, with Bet365 odds
```

## Next steps

1. **Add lower divisions (E1, T2):** Teams moving between divisions link the leagues together,
   so the strength of promoted teams is estimated from real data rather than a fixed prior.
2. **xG data:** Using expected goals instead of goals substantially reduces noise in predictions.
3. **Calibration plot:** When the model says 60%, does it really happen 60% of the time?
4. **Bivariate Poisson / negative binomial:** Alternatives that model goals more flexibly.
5. **Bayesian version (PyMC):** Team strengths with uncertainty intervals instead of point estimates.

## References

- Dixon, M. J. & Coles, S. G. (1997). *Modelling Association Football Scores and
  Inefficiencies in the Football Betting Market.* Applied Statistics 46(2).
- Maher, M. J. (1982). *Modelling association football scores.* Statistica Neerlandica 36(3).
- Constantinou, A. & Fenton, N. (2012). *Solving the problem of inadequate scoring rules
  for assessing probabilistic football forecast models.* (RPS metric)

## License

MIT
