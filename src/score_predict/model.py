"""Gol modelleri.

DixonColes
    Dixon & Coles (1997) modeli. Her takımın bir hücum ve bir savunma
    parametresi var; bunlar maksimum olabilirlik ile birlikte tahmin edilir.

        log λ = μ + ev + hücum[ev sahibi] + savunma[deplasman]   (ev sahibi gol beklentisi)
        log ν = μ +      hücum[deplasman] + savunma[ev sahibi]   (deplasman gol beklentisi)

    savunma > 0 "daha çok gol yiyor" demektir. Bağımsız Poisson'a ek olarak
    0-0, 1-0, 0-1 ve 1-1 skorları ρ (rho) parametresiyle düzeltilir. Eski
    maçlar exp(-ξ · gün) ağırlığıyla zayıflatılır; az maçı olan takımlar için
    L2 cezası (normal önsel) değerleri lig ortalamasına doğru çeker.

RatioPoisson
    Karşılaştırma için klasik "gol oranı" yöntemi: takımın maç başına attığı
    ve yediği golün lig ortalamasına oranı. Optimizasyon yok.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def score_matrix(lam: float, nu: float, rho: float = 0.0, max_goals: int = 10) -> np.ndarray:
    """P(ev sahibi = i, deplasman = j) matrisi; satır ev sahibi, sütun deplasman."""
    goals = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, nu))
    if rho:
        m[0, 0] *= 1 - lam * nu * rho
        m[0, 1] *= 1 + lam * rho
        m[1, 0] *= 1 + nu * rho
        m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()


class GoalModel:
    """Ortak arayüz: fit(df) ve expected_goals / predict."""

    max_goals = 10
    rho = 0.0

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        raise NotImplementedError

    def predict(self, home: str, away: str) -> np.ndarray:
        lam, nu = self.expected_goals(home, away)
        return score_matrix(lam, nu, self.rho, self.max_goals)


@dataclass
class _Data:
    h: np.ndarray
    a: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    n: int


class DixonColes(GoalModel):
    """Dixon-Coles modeli.

    Parametreler
    ----------
    xi : günlük zaman azalma katsayısı. 0 = tüm maçlar eşit;
         0.002 ≈ bir yıl önceki maç yarı ağırlıkta.
    l2 : hücum/savunma parametrelerine uygulanan L2 cezası (önsel hassasiyeti).
         Büyük değer = takımlar ortalamaya daha çok çekilir.
    use_rho : False ise düşük skor düzeltmesi kapalı (bağımsız Poisson).
    newcomer_prior : (hücum, savunma) — eğitim verisinde yalnızca son
         `newcomer_days` günde görünen takımlar (ör. yeni yükselenler) 0 yerine
         bu değerlere doğru çekilir. Değerler E0/T1'de yükselen takımların ilk
         sezon ortalamalarından alındı.
    max_goals : skor matrisinin boyutu.

    Varsayılanlar 2018-2020 dönemi backtest'iyle seçildi (bkz. README).
    """

    def __init__(self, xi: float = 0.002, l2: float = 5.0, use_rho: bool = True,
                 newcomer_prior: tuple[float, float] = (-0.2, 0.15), newcomer_days: int = 330,
                 max_goals: int = 10):
        self.newcomer_prior = newcomer_prior
        self.newcomer_days = newcomer_days
        self.xi = xi
        self.l2 = l2
        self.use_rho = use_rho
        self.max_goals = max_goals
        self.teams_: list[str] = []

    # ---- eğitim -------------------------------------------------------
    def fit(self, df: pd.DataFrame, ref_date: pd.Timestamp | None = None) -> "DixonColes":
        teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        ref = pd.Timestamp(ref_date) if ref_date is not None else df["date"].max()
        days = (ref - df["date"]).dt.days.to_numpy(dtype=float)
        d = _Data(
            h=df["home"].map(idx).to_numpy(), a=df["away"].map(idx).to_numpy(),
            x=df["hg"].to_numpy(dtype=float), y=df["ag"].to_numpy(dtype=float),
            w=np.exp(-self.xi * np.clip(days, 0, None)), n=len(teams),
        )
        n = d.n
        # Yeni takımlar için önsel merkezler
        cutoff = ref - pd.Timedelta(days=self.newcomer_days)
        self.prior_a_, self.prior_d_ = np.zeros(n), np.zeros(n)
        if df["date"].min() < cutoff:
            first = pd.concat([df[["date", "home"]].rename(columns={"home": "t"}),
                               df[["date", "away"]].rename(columns={"away": "t"})]).groupby("t")["date"].min()
            new = np.array([first[t] >= cutoff for t in teams])
            self.prior_a_[new], self.prior_d_[new] = self.newcomer_prior
        self.newcomers_ = [t for t, f in zip(teams, self.prior_a_ != 0) if f]
        counts = pd.concat([df["home"], df["away"]]).value_counts()
        self.matches_ = np.array([counts[t] for t in teams])
        x0 = np.zeros(3 + 2 * n)
        x0[3:3 + n], x0[3 + n:] = self.prior_a_, self.prior_d_
        x0[0] = np.log(max((d.x + d.y).mean() / 2, 0.1))
        x0[1] = 0.2
        rho_b = (-0.25, 0.25) if self.use_rho else (0.0, 0.0)
        bounds = [(None, None), (None, None), rho_b] + [(-4, 4)] * (2 * n)
        res = minimize(self._objective, x0, args=(d,), jac=True,
                       method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        if not res.success and "ABNORMAL" not in str(res.message):
            raise RuntimeError(f"Optimizasyon başarısız: {res.message}")

        self.teams_ = teams
        self._idx = idx
        self.mu_, self.home_adv_, self.rho = res.x[0], res.x[1], res.x[2]
        a, s = res.x[3:3 + n], res.x[3 + n:]
        self.attack_ = a - a.mean()
        self.defence_ = s - s.mean()
        self.loglik_ = -res.fun
        return self

    def _objective(self, p: np.ndarray, d: _Data):
        n = d.n
        mu0, home, rho = p[0], p[1], p[2]
        A = p[3:3 + n] - p[3:3 + n].mean()
        D = p[3 + n:] - p[3 + n:].mean()

        el = mu0 + home + A[d.h] + D[d.a]
        em = mu0 + A[d.a] + D[d.h]
        lam, nu = np.exp(el), np.exp(em)

        m00 = ((d.x == 0) & (d.y == 0)).astype(float)
        m01 = ((d.x == 0) & (d.y == 1)).astype(float)
        m10 = ((d.x == 1) & (d.y == 0)).astype(float)
        m11 = ((d.x == 1) & (d.y == 1)).astype(float)
        tau = 1 - m00 * lam * nu * rho + m01 * lam * rho + m10 * nu * rho - m11 * rho
        tau = np.maximum(tau, 1e-10)

        ll = d.w * (np.log(tau) + d.x * el - lam + d.y * em - nu)
        Ar, Dr = A - self.prior_a_, D - self.prior_d_
        pen = 0.5 * self.l2 * (Ar @ Ar + Dr @ Dr)
        f = -ll.sum() + pen

        # analitik gradyan
        dtau_l = -m00 * lam * nu * rho + m01 * lam * rho
        dtau_m = -m00 * lam * nu * rho + m10 * nu * rho
        dtau_r = -m00 * lam * nu + m01 * lam + m10 * nu - m11
        gl = d.w * (d.x - lam + dtau_l / tau)
        gm = d.w * (d.y - nu + dtau_m / tau)

        gA = np.bincount(d.h, gl, n) + np.bincount(d.a, gm, n)
        gD = np.bincount(d.a, gl, n) + np.bincount(d.h, gm, n)
        gA = -gA + self.l2 * Ar
        gD = -gD + self.l2 * Dr
        g = np.empty_like(p)
        g[0] = -(gl.sum() + gm.sum())
        g[1] = -gl.sum()
        g[2] = -(d.w * dtau_r / tau).sum()
        g[3:3 + n] = gA - gA.mean()   # ortalamadan arındırmanın zincir kuralı
        g[3 + n:] = gD - gD.mean()
        return f, g

    # ---- tahmin -------------------------------------------------------
    def _strength(self, team: str) -> tuple[float, float]:
        if team in self._idx:
            i = self._idx[team]
            return self.attack_[i], self.defence_[i]
        # Verisi hiç olmayan takım: yeni yükselen takım önselini kullan.
        return self.newcomer_prior

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        ah, dh = self._strength(home)
        aa, da = self._strength(away)
        lam = np.exp(self.mu_ + self.home_adv_ + ah + da)
        nu = np.exp(self.mu_ + aa + dh)
        return float(lam), float(nu)

    def ratings(self) -> pd.DataFrame:
        """Takım güçleri; 'net' = hücum - savunma (büyük olan daha iyi)."""
        r = pd.DataFrame({"team": self.teams_, "matches": self.matches_,
                          "attack": self.attack_, "defence": self.defence_})
        r["net"] = r["attack"] - r["defence"]
        return r.sort_values("net", ascending=False).reset_index(drop=True)


class RatioPoisson(GoalModel):
    """Klasik oran yöntemi (karşılaştırma tabanı)."""

    def __init__(self, max_goals: int = 10):
        self.max_goals = max_goals

    def fit(self, df: pd.DataFrame, ref_date=None) -> "RatioPoisson":
        self.avg_h_ = df["hg"].mean()
        self.avg_a_ = df["ag"].mean()
        home = df.groupby("home").agg(gf=("hg", "mean"), ga=("ag", "mean"))
        away = df.groupby("away").agg(gf=("ag", "mean"), ga=("hg", "mean"))
        self.h_att_ = (home["gf"] / self.avg_h_).to_dict()
        self.h_def_ = (home["ga"] / self.avg_a_).to_dict()
        self.a_att_ = (away["gf"] / self.avg_a_).to_dict()
        self.a_def_ = (away["ga"] / self.avg_h_).to_dict()
        return self

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        f = lambda d, k: max(d.get(k, 1.0), 0.1)  # noqa: E731  (bilinmeyen takım = ortalama)
        lam = self.avg_h_ * f(self.h_att_, home) * f(self.a_def_, away)
        nu = self.avg_a_ * f(self.a_att_, away) * f(self.h_def_, home)
        return lam, nu
