"""Loads config.toml. Unknown or missing settings fail loudly instead of being ignored."""
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class LLMConfig:
    writer_model: str
    analyst_model: str
    samples_per_stock: int
    requests_per_minute: int
    max_requests_per_day: int
    sector_adjust: bool


@dataclass(frozen=True)
class ScreenConfig:
    finalists: int


@dataclass(frozen=True)
class PortfolioConfig:
    starting_cash: float
    positions: int
    max_weight: float
    max_sector_weight: float
    max_per_sector: int
    sell_rank: int
    max_swaps: int
    min_trade: float
    cost_bps: float


@dataclass(frozen=True)
class Config:
    llm: LLMConfig
    screen: ScreenConfig
    portfolio: PortfolioConfig

    def as_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path) -> Config:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    cfg = Config(LLMConfig(**raw["llm"]), ScreenConfig(**raw["screen"]), PortfolioConfig(**raw["portfolio"]))
    p = cfg.portfolio
    if p.sell_rank < p.positions:
        raise ValueError("sell_rank must be at least as large as positions")
    if not (0 < p.max_weight <= 1 and 0 < p.max_sector_weight <= 1):
        raise ValueError("max_weight and max_sector_weight must be between 0 and 1")
    return cfg
