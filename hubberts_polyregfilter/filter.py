"""Global polynomial projection on an entire contiguous IQ dwell."""
from dataclasses import dataclass
import numpy as np
from .order import (
    PolynomialOrderDiagnostics, polynomial_order_diagnostics, validate_iq,
)
from ._polynomial import polynomial_projection
from .radar import Radar


@dataclass(frozen=True)
class RegressionResult:
    samples: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray
    order: int | None
    status: str
    diagnostics: PolynomialOrderDiagnostics | None = None


class RegressionFilter:
    """Set order for metadata-independent fits; otherwise select adaptively.

    process() reports unavailable selection and returns unchanged IQ. The
    fit() raises in that situation. Full projection at N-1 is
    allowed for numerical experiments and explicitly marked degenerate.
    """
    def __init__(self, beta=1.0, *, radar=None, order=None, bypass=False):
        if radar is not None and not isinstance(radar, Radar):
            raise TypeError('radar must be a Radar instance')
        self.radar = radar
        self.beta = beta
        self.order = order
        self.bypass = bypass
        if bypass and order is not None:
            raise ValueError('Choose bypass or a fixed order, not both')
        self.result = None

    @property
    def beta(self):
        return self._beta

    @beta.setter
    def beta(self, value):
        if not np.isfinite(value) or value < 0:
            raise ValueError('beta must be finite and non-negative')
        self._beta = float(value)

    def _component(self, field, part):
        if self.result is None:
            return None
        return getattr(getattr(self.result, field), part).copy()

    i_signal = property(lambda self: self._component('samples', 'real'))
    q_signal = property(lambda self: self._component('samples', 'imag'))
    fitted_i = property(lambda self: self._component('fitted', 'real'))
    fitted_q = property(lambda self: self._component('fitted', 'imag'))
    residual_i = property(lambda self: self._component('residual', 'real'))
    residual_q = property(lambda self: self._component('residual', 'imag'))
    selected_order = property(lambda self: None if self.result is None else self.result.order)
    order_diagnostics = property(lambda self: None if self.result is None else self.result.diagnostics)
    cnr_diagnostics = property(lambda self: None if self.order_diagnostics is None else self.order_diagnostics.cnr_diagnostics)

    def process(self, samples, *, pulse_indices=None, noise_power=None,
                cnr_db=None, normalized_clutter_width=None, prf_hz=None,
                wavelength_m=None, scan_rate_deg_per_second=None):
        """Filter one finite, regularly spaced, contiguous IQ dwell.

        Fixed order and bypass ignore selection metadata. Otherwise, use
        configured radar settings or supply explicit selection parameters.
        Non-None per-dwell parameters override configured radar settings.
        Unavailable selection returns unchanged IQ; inspect result.status.
        """
        self.result = None
        z = np.asarray(samples, dtype=complex)
        i, q = validate_iq(z.real, z.imag)
        if pulse_indices is not None:
            slots = np.asarray(pulse_indices)
            if slots.shape != z.shape or not np.isfinite(slots).all() or not np.all(np.diff(slots) == 1):
                raise ValueError('Pulse indices must describe contiguous slots')
        diagnostics = None
        degree = self.order
        if degree is not None and (
            isinstance(degree, bool) or not isinstance(degree, (int, np.integer))
            or not 0 <= degree < len(z)
        ):
            raise ValueError('Order must be an integer from zero to sample_count - 1')
        status = 'bypass' if self.bypass else 'filtered'
        if not self.bypass and degree is None:
            diagnostics = polynomial_order_diagnostics(
                self.beta, i, q, radar=self.radar, noise_power=noise_power, cnr_db=cnr_db,
                normalized_clutter_width=normalized_clutter_width,
                prf_hz=prf_hz, wavelength_m=wavelength_m,
                scan_rate_deg_per_second=scan_rate_deg_per_second)
            degree = diagnostics.order
            status = 'filtered' if diagnostics.status == 'selected' else diagnostics.status
        if status == 'filtered':
            fitted, residual = polynomial_projection(z, degree)
            if degree == len(z)-1:
                status = 'degenerate_full_projection'
        else:
            fitted, residual = np.zeros_like(z), z.copy()
        arrays = [z.copy(), fitted, residual]
        for values in arrays:
            values.setflags(write=False)
        self.result = RegressionResult(*arrays, degree, status, diagnostics)
        return self.result

    def fit(self, i_signal, q_signal, **selection):
        self.result = None
        i, q = validate_iq(i_signal, q_signal)
        result = self.process(i+1j*q, **selection)
        if result.status == 'unavailable':
            raise ValueError(f'Adaptive selection unavailable: {result.diagnostics.reason}')
        return result.residual.real.copy(), result.residual.imag.copy()
