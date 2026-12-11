"""Finite-dwell energy response and Hubbert (2025) Appendix B interpolation.

This is not spectral multiplication implementing the regression filter. The
energy response predicts total energy transmission for individual tones;
white input noise has expected output bin power noise_power/N * response.
"""
from dataclasses import dataclass
import numpy as np
from ._polynomial import polynomial_basis

def power_spectrum(samples):
    z = np.asarray(samples, dtype=complex)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError('Spectrum requires a finite contiguous one-dimensional sequence')
    return np.fft.fftshift(np.fft.fftfreq(len(z))), np.abs(np.fft.fftshift(np.fft.fft(z)))**2/len(z)**2


def _mean_frequency(bins):
    """Circular lag-one mean, in cycles per pulse, for the velocity test."""
    total = float(bins.sum())
    if total <= 0:
        return None
    frequencies = np.fft.fftshift(np.fft.fftfreq(len(bins)))
    lag_one = np.sum(bins*np.exp(2j*np.pi*frequencies))
    if abs(lag_one)/total <= np.finfo(float).eps:
        return None
    return float(np.angle(lag_one)/(2*np.pi))


# Published protocol, not a fitted approximation to the analytical response.
PAPER_WIDTHS_64 = {2:3,3:3,4:5,5:5,6:7,7:7,8:7,9:9,10:9,11:9,
                   12:11,13:11,14:11,15:13,16:13,17:15,18:15,19:15}


def energy_response(sample_count, order, frequencies=None):
    basis = polynomial_basis(sample_count, order)
    if frequencies is None:
        f = np.fft.fftshift(np.fft.fftfreq(sample_count))
        gain = 1-np.sum(np.abs(np.fft.fftshift(np.fft.fft(basis, axis=0), axes=0))**2, axis=1)/sample_count
        return f, np.clip(gain, 0., 1.)
    f = np.asarray(frequencies, dtype=float)
    if f.ndim != 1 or not np.isfinite(f).all():
        raise ValueError('Frequencies must be a finite one-dimensional array')
    tones = np.exp(2j*np.pi*np.arange(sample_count)[:, None]*f)
    residual = tones-basis@(basis.T@tones)
    return f, np.sum(np.abs(residual)**2, axis=0)/sample_count


def gap_half_width(sample_count, order):
    """Central connected bins below the Nyquist response minus 1 dB.

    The first bin outside that region is retained as side support. Both odd
    and even sequence lengths use the actual f=.5 response as reference.
    """
    f = np.arange(sample_count//2+1)/sample_count
    _, response = energy_response(sample_count, order, f)
    nyquist = energy_response(sample_count, order, np.array([.5]))[1][0]
    if nyquist <= 1e-12:
        raise ValueError('No usable Nyquist passband')
    outside = np.flatnonzero(response >= nyquist*10**(-.1))
    if not len(outside):
        raise ValueError('No interpolation boundary')
    return max(0, int(outside[0])-1)


@dataclass(frozen=True)
class InterpolationResult:
    initialized: np.ndarray
    corrected: np.ndarray
    half_width: int
    status: str
    reason: str
    iterations: int
    mean_index: float | None = None
    sigma_index: float | None = None
    width_source: str = 'explicit'


def interpolate_gap(bins, *, order=None, half_width=None, edge_points=3,
                    velocity_threshold=.2, tolerance=1e-6, max_iterations=50,
                    width_policy='paper_table_if_available'):
    """Return corrected *power only*, preserving all bins outside [-L,L].

    Resolve apparent Appendix B typos: zeta = local P_T, a negative Gaussian
    exponent, and replacement over [-L,L]. Use |V_est|/Nyquist for B5 so the
    decision is symmetric in velocity. E, threshold and iterations are exposed.
    Failed fits retain the edge-average initialization and carry a reason.
    """
    p = np.asarray(bins, dtype=float)
    if p.ndim != 1 or len(p) < 4 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError('Finite non-negative centered power bins are required')
    if isinstance(edge_points, bool) or not isinstance(edge_points, (int, np.integer)) or edge_points < 1:
        raise ValueError('edge_points must be a positive integer')
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    if order is not None and (isinstance(order, bool) or not isinstance(order, (int, np.integer)) or not 0 <= order < len(p)):
        raise ValueError('Order must be an integer from zero to sample_count - 1')
    if not 0 <= velocity_threshold <= 1 or not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError('Invalid interpolation convergence/velocity settings')
    width_source = 'explicit'
    if width_policy not in ('paper_table_if_available', 'response'):
        raise ValueError('Unknown interpolation width policy')
    if half_width is None:
        if order is None:
            raise ValueError('Specify an order or gap half width')
        if width_policy == 'paper_table_if_available' and len(p) == 64 and order in PAPER_WIDTHS_64:
            half_width = (PAPER_WIDTHS_64[order]-1)//2
            width_source = 'paper_table_B1_N64'
        else:
            half_width = gap_half_width(len(p), order)
            width_source = 'analytical_energy_response_1dB'
    if isinstance(half_width, bool) or not isinstance(half_width, (int, np.integer)) or half_width < 0:
        raise ValueError('Gap half width must be a non-negative integer')
    center, l, e = len(p)//2, int(half_width), edge_points
    initial = p.copy()

    def result(status, reason, iterations=0, corrected=None, mean=None, sigma=None):
        a = initial.copy()
        b = initial.copy() if corrected is None else corrected.copy()
        a.setflags(write=False); b.setflags(write=False)
        return InterpolationResult(a, b, l, status, reason, iterations, mean, sigma, width_source)

    if center-l-e < 0 or center+l+e >= len(p):
        return result('unavailable', 'insufficient_side_support')
    gap = slice(center-l, center+l+1)
    initial[gap] = (p[center-l-1]+p[center+l+1])/2
    mean_frequency = _mean_frequency(initial)
    if mean_frequency is None:
        return result('fallback', 'undefined_initial_velocity')
    if abs(mean_frequency)*2 >= velocity_threshold:
        return result('linear', 'velocity_outside_gaussian_threshold')
    local = slice(center-l-e, center+l+e+1)
    x = np.arange(-l-e, l+e+1, dtype=float)
    gap_x = np.arange(-l, l+1, dtype=float)
    current = initial.copy()
    for iteration in range(1, max_iterations+1):
        weights = current[local]
        total = float(weights.sum())
        if total <= 0:
            return result('fallback', 'zero_local_power', iteration)
        mean = float(np.sum(x*weights)/total)
        sigma = float(np.sqrt(np.sum(weights*(x-mean)**2)/total))
        if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
            return result('fallback', 'invalid_gaussian_width', iteration)
        replacement = total/(np.sqrt(2*np.pi)*sigma)*np.exp(-.5*((gap_x-mean)/sigma)**2)
        if not np.isfinite(replacement).all():
            return result('fallback', 'nonfinite_gaussian', iteration)
        change = np.linalg.norm(replacement-current[gap])/max(np.linalg.norm(current[gap]), np.finfo(float).tiny)
        current[gap] = replacement
        if change <= tolerance:
            return result('gaussian', 'converged', iteration, current, mean, sigma)
    return result('fallback', 'nonconvergence', max_iterations)
