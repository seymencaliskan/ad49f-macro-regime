"""All tunable settings live here so every experiment is explicit and logged."""
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

# Market series: never revised, use the value on the last trading day <= decision date.
MARKET_SERIES = {"T10Y3M": "curve", "VIXCLS": "vix", "BAA10Y": "credit"}
# Macro series: revised, use ALFRED vintages (value as known on the decision date).
MACRO_SERIES = {"CPIAUCSL": "cpi_yoy", "UNRATE": "unrate_3m", "INDPRO": "indpro_yoy"}
CASH_SERIES = "DTB3"  # 3-month T-bill, secondary market, % annualised
ASSETS = ["SPY", "IEF", "GLD"]
# professional peer funds (pre-registered, addendum 2): used for comparison only, never traded
PEERS = {"MALOX": "BlackRock Global Allocation", "PAAIX": "PIMCO All Asset",
         "ABRZX": "Invesco Balanced-Risk Allocation", "VBIAX": "Vanguard Balanced Index (60/40)"}

ALL_FEATURES = ["curve", "vix", "credit", "cpi_yoy", "unrate_3m", "indpro_yoy"]


@dataclass(frozen=True)
class Config:
    # --- sample ---
    feature_start: str = "1990-01-31"   # first month the regime model may learn from
    backtest_start: str = "2004-12-31"  # first decision date -> first return Jan 2005 (GLD from Nov 2004)
    dev_end: str = "2016-12-31"         # development sample ends here
    oos_end: str = "2025-12-31"         # out-of-sample ends here
    min_train_months: int = 60          # regime model needs this much history before first fit

    # --- regime model ---
    model: str = "kmeans"               # "kmeans" | "hmm" | "static"
    k: int = 3
    features: tuple = tuple(ALL_FEATURES)
    random_state: int = 42
    hmm_restarts: int = 3
    hmm_persistence: float = 0.0        # >0: switch regime only if filtered prob of new regime >= this

    # --- weights ---
    max_weight: float = 0.60
    shrink_n0: int = 24                 # prior strength (months) pulling regime weights to the static mix
    static_weights: dict = field(default_factory=lambda: {"SPY": 1/3, "IEF": 1/3, "GLD": 1/3})

    # --- execution and costs ---
    execution_lag_days: int = 1         # trade on the close of the next trading day after the signal
    cost_bps: float = 5.0
    slippage_bps: float = 2.0

    # --- trend filter (version e, Faber 2007): SPY below its 10-month SMA -> SPY weight to T-bills
    trend_filter: bool = False
    trend_months: int = 10

    # --- emergency check (version d) ---
    emergency: bool = False
    emergency_vix: float = 35.0
    emergency_credit_jump: float = 0.50  # weekly rise in Baa-10y spread, percentage points
    emergency_rule: str = "halve_spy"    # "halve_spy" (pre-registered, Dec 7) | "stress_weights" (original)

    @property
    def total_cost(self) -> float:
        return (self.cost_bps + self.slippage_bps) / 1e4

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)
