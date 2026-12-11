"""Small instrument configuration for automatic CNR and order selection."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .order import estimate_cnr, polynomial_order_diagnostics


def _finite_scalar(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    return value


@dataclass(frozen=True, kw_only=True)
class Radar:
    """Reusable settings for a regularly sampled radar dwell.

    noise_power is full-band complex receiver-noise power in raw IQ units².
    Optional calibration_db obeys dBm = calibration_db + 10*log10(raw_power).
    Use from_calibration() to convert a measured/configured dBm noise floor.
    These are caller-supplied settings, not independently verified metadata.
    """

    prf_hz: float
    wavelength_m: float
    scan_rate_deg_per_second: float
    noise_power: float
    calibration_db: float | None = None

    def __post_init__(self):
        for name in ('prf_hz', 'wavelength_m', 'scan_rate_deg_per_second', 'noise_power'):
            value = _finite_scalar(name, getattr(self, name))
            minimum_ok = value >= 0 if name == 'scan_rate_deg_per_second' else value > 0
            if not minimum_ok:
                constraint = 'non-negative' if name == 'scan_rate_deg_per_second' else 'positive'
                raise ValueError(f'{name} must be {constraint}')
            object.__setattr__(self, name, value)
        if self.calibration_db is not None:
            object.__setattr__(self, 'calibration_db',
                               _finite_scalar('calibration_db', self.calibration_db))

    @classmethod
    def from_calibration(cls, *, prf_hz, wavelength_m, scan_rate_deg_per_second,
                         noise_floor_dbm, calibration_db):
        """Build settings using raw_noise = 10**((noise_floor_dbm-calibration_db)/10)."""
        floor = _finite_scalar('noise_floor_dbm', noise_floor_dbm)
        calibration = _finite_scalar('calibration_db', calibration_db)
        with np.errstate(over='ignore', under='ignore'):
            power = float(np.power(10., (floor-calibration)/10))
        return cls(prf_hz=prf_hz, wavelength_m=wavelength_m,
                   scan_rate_deg_per_second=scan_rate_deg_per_second,
                   noise_power=power, calibration_db=calibration)

    def estimate_cnr(self, samples):
        """Estimate CNR from this dwell's degree-two fit and configured noise."""
        return estimate_cnr(samples, noise_power=self.noise_power,
                            noise_source='configured_radar_noise',
                            calibration_db=self.calibration_db)

    def select_order(self, samples, *, beta=1.0, **selection):
        """Return order/CNR diagnostics, using optional per-dwell overrides."""
        z = np.asarray(samples, dtype=complex)
        return polynomial_order_diagnostics(beta, z.real, z.imag,
                                            radar=self, **selection)
