"""Download FRED/ALFRED series and ETF prices into data/raw/. Needs FRED_API_KEY in .env."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from macroregime.data import download_fred, download_peers, download_prices  # noqa: E402

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"   # all | fred | prices | peers
    if only in ("all", "fred"):
        download_fred()
    if only in ("all", "prices"):
        download_prices()
    if only in ("all", "peers"):
        download_peers()
