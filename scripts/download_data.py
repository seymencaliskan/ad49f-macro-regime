"""Download FRED/ALFRED series and ETF prices into data/raw/. Needs FRED_API_KEY in .env."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from macroregime.data import download_fred, download_prices  # noqa: E402

if __name__ == "__main__":
    download_fred()
    download_prices()
