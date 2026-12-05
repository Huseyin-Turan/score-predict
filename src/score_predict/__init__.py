"""score-predict: Dixon-Coles tabanlı futbol maç tahmin modeli."""

from .data import load_csv, load_league
from .markets import btts, outcome, over_under, summary, top_scores
from .model import DixonColes, RatioPoisson, score_matrix

__all__ = ["DixonColes", "RatioPoisson", "score_matrix", "load_csv", "load_league",
           "outcome", "over_under", "btts", "top_scores", "summary"]
__version__ = "0.1.0"
