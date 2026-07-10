"""Length-unit handling for calibration.

All internal geometry is stored in **pixels**; all reported morphology is stored
in **micrometres** (``um``) for length and **square micrometres** (``um2``) for
area. This module converts a user-entered scale-bar length (in whatever unit the
micrograph states) into micrometres, and converts metadata pixel sizes (usually
in metres) into micrometres.

Keeping every unit conversion in one place makes the calibration math auditable
(see ``docs/ALGORITHMS.md``).
"""

from __future__ import annotations

# Multiplicative factor to convert a value in the given unit into micrometres.
# Accepts common ASCII spellings and the micro sign / Greek mu for micrometres.
_TO_MICRON: dict[str, float] = {
    "nm": 1e-3,
    "nanometer": 1e-3,
    "nanometre": 1e-3,
    "um": 1.0,
    "µm": 1.0,      # U+00B5 micro sign
    "μm": 1.0,      # U+03BC greek small letter mu
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometre": 1.0,
    "mm": 1e3,
    "millimeter": 1e3,
    "millimetre": 1e3,
    "cm": 1e4,
    "centimeter": 1e4,
    "centimetre": 1e4,
    "m": 1e6,
    "meter": 1e6,
    "metre": 1e6,
}

# Canonical display spelling.
MICRON = "µm"
MICRON2 = "µm²"

SUPPORTED_UNITS = tuple(sorted({"nm", "µm", "um", "mm", "cm", "m"}))


def normalize_unit(unit: str) -> str:
    """Return a canonical, lower-cased key for a unit string.

    Raises ``ValueError`` for unrecognized units so calibration never silently
    proceeds with a wrong scale.
    """
    key = unit.strip().lower()
    # Normalize the two distinct Unicode "micro" code points to a common key.
    key = key.replace("μm", "µm")
    if key not in _TO_MICRON:
        raise ValueError(
            f"Unrecognized length unit {unit!r}. Supported: {', '.join(SUPPORTED_UNITS)}"
        )
    return key


def to_micron(value: float, unit: str) -> float:
    """Convert ``value`` expressed in ``unit`` into micrometres."""
    return float(value) * _TO_MICRON[normalize_unit(unit)]


def meters_to_micron(value_m: float) -> float:
    """Convert a length in metres (as SEM metadata stores pixel size) to µm."""
    return float(value_m) * 1e6
