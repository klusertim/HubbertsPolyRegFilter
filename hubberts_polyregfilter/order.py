"""Hubbert et al. (2025), section 2c and Appendix A; powers are mean |IQ|²."""
from dataclasses import dataclass, replace
from math import ceil
import numpy as np
from ._polynomial import polynomial_projection

REFERENCE_WAVELENGTH_M = .1068
MINIMUM_SAMPLE_COUNT = 4


@dataclass(frozen=True)
class CNRDiagnostics:
    fitted_power: float
    residual_power: float
    noise_power: float
    cnr_db: float
    noise_source: str
    spectral_central_power: float
    fitted_power_dBM: float | None = None
    noise_power_dBM: float | None = None


@dataclass(frozen=True)
class PolynomialOrderDiagnostics:
    sample_count: int
    cnr_db: float | None
    normalized_clutter_width: float | None
    normalized_order: float | None
    order: int | None
    status: str
    reason: str = ''
    clutter_width: float | None = None
    nyquist_velocity: float | None = None
    wavelength_scale: float | None = None
    extrapolated: bool = False
    cnr_diagnostics: CNRDiagnostics | None = None
    scan_rate_deg_per_second: float | None = None
    scan_rate_source: str | None = None

    @property
    def cnr(self):
        return None if self.cnr_db is None else float(10**(self.cnr_db/10))


def validate_iq(i_signal, q_signal):
    i, q = np.asarray(i_signal), np.asarray(q_signal)
    if np.iscomplexobj(i) or np.iscomplexobj(q):
        raise ValueError('I and Q components must be real-valued')
    if i.ndim != 1 or q.ndim != 1:
        raise ValueError('I and Q must be one-dimensional arrays')
    if len(i) != len(q):
        raise ValueError('I and Q must contain the same number of samples')
    if len(i) < MINIMUM_SAMPLE_COUNT:
        raise ValueError('I and Q must contain at least 4 samples')
    if not np.isfinite(i).all() or not np.isfinite(q).all():
        raise ValueError('I and Q require finite paired samples; select a contiguous block first')
    return i.astype(float), q.astype(float)


def estimate_cnr(samples, *, noise_power, noise_source='explicit_raw_power', calibration_db=None):
    """Degree-two fitted power / full-band receiver noise in raw IQ power units.

    Fitted power retains its finite-sample noise/weather contribution, as in
    the paper's proxy. Residual power is diagnostic, never receiver noise.
    """
    z = np.asarray(samples, dtype=complex)
    if z.ndim != 1 or len(z) < 4 or not np.isfinite(z).all():
        raise ValueError('CNR requires at least 4 finite contiguous samples')
    if noise_power is None or not np.isfinite(noise_power) or noise_power <= 0:
        raise ValueError('Positive finite receiver noise_power in raw IQ power units is required')
    fitted, residual = polynomial_projection(z, 2)
    power = float(np.mean(np.abs(fitted)**2))
    remaining = float(np.mean(np.abs(residual)**2))
    bins = np.abs(np.fft.fft(z))**2/len(z)**2
    cnr = float(10*np.log10(power/noise_power)) if power > 0 else -np.inf
    dbm = None if calibration_db is None else (calibration_db+10*np.log10(power) if power > 0 else -np.inf)
    noise_dbm = None if calibration_db is None else calibration_db+10*np.log10(noise_power)
    return CNRDiagnostics(power, remaining, float(noise_power), cnr, noise_source,
                          float(bins[[0, 1, -1]].sum()), dbm, noise_dbm)


def order_from_parameters(sample_count, cnr_db, normalized_clutter_width):
    """Appendix A with CNR in dB and width sigma_v / Nyquist.

    A bypass has order=None, unlike degree zero (mean subtraction).
    Saturation is unavailable rather than clipping to N-1. The extrapolation
    flag covers CNR outside 10--60 dB and widths beyond the simulation grid.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)) or sample_count < 4:
        raise ValueError('At least 4 samples are required')
    if not np.isfinite(normalized_clutter_width) or normalized_clutter_width < 0:
        raise ValueError('Normalized clutter width must be finite and non-negative')
    if np.isnan(cnr_db) or np.isposinf(cnr_db):
        raise ValueError('CNR must be finite or negative infinity for zero signal')
    w = float(normalized_clutter_width)
    coefficient = -2.0428*w*w+.6490*w
    # Table A1: maximum alpha=30 deg/s, Ts=.003 s, lambda=.1068 m.
    width_limit = (.03+.017*30)/(.1068/(4*.003))
    common = dict(sample_count=int(sample_count), cnr_db=float(cnr_db),
                  normalized_clutter_width=w, normalized_order=coefficient,
                  extrapolated=bool(cnr_db < 10 or cnr_db > 60 or w > width_limit))
    if coefficient < 0 or w >= .6490/2.0428:
        return PolynomialOrderDiagnostics(**common, order=None, status='unavailable', reason='invalid_empirical_width')
    if cnr_db <= 0 or w == 0:
        return PolynomialOrderDiagnostics(**common, order=None, status='bypass', reason='nonpositive_cnr_or_zero_width')
    degree = ceil(coefficient*cnr_db**(2/3)*sample_count)
    if degree >= sample_count-1:
        return PolynomialOrderDiagnostics(**common, order=None, status='unavailable', reason='saturating_order')
    return PolynomialOrderDiagnostics(**common, order=degree, status='selected')


def polynomial_order_diagnostics(beta, i_signal, q_signal, *, noise_power=None,
                                 cnr_db=None, normalized_clutter_width=None,
                                 prf_hz=None, wavelength_m=None,
                                 scan_rate_deg_per_second=None, radar=None):
    """Select a degree using explicit noise and radar parameters.

    Explicit CNR overrides noise_power. Explicit normalized width overrides
    the physical width model; beta multiplies either width. Missing required
    metadata returns an unavailable status instead of inventing defaults.
    A Radar supplies defaults; non-None per-dwell values override them.
    """
    if not np.isfinite(beta) or beta < 0:
        raise ValueError('beta must be finite and non-negative')
    i, q = validate_iq(i_signal, q_signal)
    noise_source = 'explicit_raw_power'
    calibration = None
    rate_from_radar = False
    if radar is not None:
        from .radar import Radar
        if not isinstance(radar, Radar):
            raise TypeError('radar must be a Radar instance')
        if noise_power is None:
            noise_power = radar.noise_power
            noise_source = 'configured_radar_noise'
        calibration = radar.calibration_db
        if prf_hz is None:
            prf_hz = radar.prf_hz
        if wavelength_m is None:
            wavelength_m = radar.wavelength_m
        if scan_rate_deg_per_second is None:
            scan_rate_deg_per_second = radar.scan_rate_deg_per_second
            rate_from_radar = True
    info = None
    if cnr_db is None:
        if noise_power is None:
            return PolynomialOrderDiagnostics(len(i), None, None, None, None,
                                              'unavailable', 'missing_receiver_noise')
        info = estimate_cnr(i+1j*q, noise_power=noise_power,
                            noise_source=noise_source, calibration_db=calibration)
        cnr_db = info.cnr_db
    width = nyquist = scale = rate = rate_source = None
    if normalized_clutter_width is None:
        parameters = {'prf_hz': prf_hz, 'wavelength_m': wavelength_m,
                      'scan_rate_deg_per_second': scan_rate_deg_per_second}
        for name, value in parameters.items():
            if value is None:
                return PolynomialOrderDiagnostics(
                    len(i), float(cnr_db), None, None, None, 'unavailable',
                    f'missing_{name}', cnr_diagnostics=info)
        rate = scan_rate_deg_per_second
        if not all(np.isfinite(v) and v > 0 for v in (prf_hz, wavelength_m)) or not np.isfinite(rate) or rate < 0:
            raise ValueError('PRF and wavelength must be positive; scan rate must be non-negative')
        rate_source = 'configured_radar' if rate_from_radar else 'explicit_per_case'
        scale = wavelength_m/REFERENCE_WAVELENGTH_M
        width = beta*scale*(.03+.017*rate)
        nyquist = wavelength_m*prf_hz/4
        normalized_clutter_width = width/nyquist
    else:
        if not np.isfinite(normalized_clutter_width) or normalized_clutter_width < 0:
            raise ValueError('Normalized clutter width must be finite and non-negative')
        normalized_clutter_width = beta*normalized_clutter_width
    result = order_from_parameters(len(i), cnr_db, normalized_clutter_width)
    return replace(result, clutter_width=width, nyquist_velocity=nyquist,
                   wavelength_scale=scale, cnr_diagnostics=info,
                   scan_rate_deg_per_second=rate, scan_rate_source=rate_source)
