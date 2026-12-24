"""Release housekeeping: no private default paths, and one Poetry version in every pin."""

import re
from pathlib import Path

from scripts import measure_verified_repair

ROOT = Path(__file__).resolve().parents[2]
POETRY_PIN = re.compile(r"poetry(?:_version)?[\"']?\s*(?:==|=|:)\s*[\"']?(\d+\.\d+\.\d+)", re.IGNORECASE)


def _pins(name):
    """Every Poetry version `name` pins."""
    return set(POETRY_PIN.findall((ROOT / name).read_text(encoding="utf-8")))


def test_the_repair_measurement_reads_its_own_checkout():
    """The default clean folder follows the checkout, not one user's drive."""
    assert measure_verified_repair.DEFAULT_CLEAN == ROOT / "artifacts" / "realistic-v2"


def test_the_test_image_pins_the_poetry_ci_uses():
    """`Dockerfile.test` checks the lock with the Poetry version CI installs."""
    pins = _pins(".github/workflows/ci.yml")
    assert len(pins) == 1
    assert _pins("Dockerfile.test") == pins
