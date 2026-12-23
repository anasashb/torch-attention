from importlib.metadata import PackageNotFoundError, version

from adlers.nlp import LinearAttention, SlidingWindowAttention
from adlers.shared import ScaledDotProductAttention
from adlers.time_series import ProbSparseAttention
from adlers.vision import (
    CrossCovarianceAttention,
    LocalAttention1d,
    LocalAttention2d,
)

__all__ = [
    "CrossCovarianceAttention",
    "LinearAttention",
    "LocalAttention1d",
    "LocalAttention2d",
    "ProbSparseAttention",
    "ScaledDotProductAttention",
    "SlidingWindowAttention",
    "__version__",
]

try:
    __version__ = version("adlers")
except PackageNotFoundError:
    __version__ = "0.0.0"
