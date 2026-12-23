"""Settings. Override with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).parents[2]
DATA = Path(os.environ.get("SVE_DATA_DIR", ROOT / "data"))
OUT = Path(os.environ.get("SVE_REPORT_DIR", ROOT / "report"))
DB = os.environ.get("SVE_DB", "postgresql://sve:sve@127.0.0.1:5434/sve")  # local container only
SHIPS = ROOT / "reference" / "ships.csv"
CALIBRATION = ROOT / "calibration.json"


class DataError(RuntimeError):
    """The input data is missing or not believable. The message says what to do."""


def check(ok, message):
    if not ok:
        raise DataError(message)
