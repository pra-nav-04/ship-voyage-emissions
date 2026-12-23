"""Settings of the flight part. Paths and errors are shared with the ship part."""
import yaml

from sve import config
from sve.config import OUT, ROOT, DataError, check  # noqa: F401  (used by the other modules)

DATA = config.DATA / "flights"


def factors():
    return yaml.safe_load((config.ROOT / "factors_flights.yaml").read_text())
