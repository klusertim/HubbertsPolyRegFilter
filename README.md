# HubbertsPolyRegFilter

Polynomial regression clutter filtering with automatic order selection and
optional power-spectrum interpolation based on Hubbert et al. (2021), DOI 10.1175/JTECH-D-20-0026.1, and Hubbert et al.
(2025), DOI 10.1175/JTECH-D-24-0029.1. The initial algorithm was established for an S-Pol radar

Requires Python >=3.10 and NumPy >=1.23.
The example also uses Matplotlib for plotting.

## Run

From this directory, run:

```bash
python main.py
```


`main.py` creates a radar configuration and synthetic IQ dwell, estimates CNR,
selects a polynomial degree, subtracts the fitted trend, and interpolates the
residual power spectrum. It prints the results and opens a four-panel figure:
I and Q versus time with the input, polynomial fit, and residual overlaid;
their complex IQ power spectra; and residual power before/after interpolation.
Time uses milliseconds and Doppler frequency uses Hz from the configured PRF. Replace the
illustrative radar settings and IQ samples with your own data.

## Radar and input

`Radar` stores PRF (Hz), wavelength (m), scan rate (degrees/s), and full-band
complex receiver-noise power in the same raw units as `|IQ|²`. Alternatively,
`Radar.from_calibration(..., noise_floor_dbm=..., calibration_db=...)` converts
noise using `power_dbm = calibration_db + 10*log10(raw_power)`.
Receiver noise must be supplied, it is not inferred.

Use one finite, one-dimensional complex IQ dwell per range gate, with at least
four consecutive, regularly spaced samples. Do not remove missing samples and
join separated blocks.

## Filter and order selection

The filter fits an orthonormal polynomial to the entire dwell and subtracts it.
This suppresses slow clutter near zero Doppler. `result.fitted` is the estimated trend and `result.residual` is filtered
IQ. CNR is estimated from the power of a degree-two fit divided by configured
receiver-noise power; the estimate can include weather and also noise.

With N samples, wavelength lambda, scan rate alpha, and multiplier beta:

```text
sigma_c = beta * (lambda / 0.1068) * (0.03 + 0.017*alpha)
w = sigma_c / (lambda * PRF / 4)
p = ceil(N * (-2.0428*w*w + 0.6490*w) * CNR_dB**(2/3))
```

`beta` is a dimensionless multiplier on the expected clutter spectrum width,
with default `1.0`. It allows adjustment for wind or other factors that make
clutter broader or narrower than the nominal scan-rate model. In the model's
intended range, increasing beta generally selects a higher degree and suppresses
a broader region near zero Doppler; this can also remove more slow weather.
Reducing beta requests a narrower modeled clutter width. Beta must be finite
and nonnegative; `beta=0` bypasses automatic filtering. It has no effect when a
fixed `order` is supplied.

The clutter width model  $0.03+0.017\alpha$ was derived from S-Pol radar and they say that it can be extended to other frequencies with wavelength scaling.

Change it in `main.py` when constructing the filter, or on an existing instance:

```python
clutter_filter = RegressionFilter(radar=radar, beta=1.5)
result = clutter_filter.process(iq)

clutter_filter.beta = 0.8
result = clutter_filter.process(iq)
```

For order selection alone, use `radar.select_order(iq, beta=1.5)`.

- `RegressionFilter(radar=radar, beta=1.0)` selects the degree automatically.
- `order=4` fixes the degree; `order=0` subtracts the mean.
- `bypass=True` leaves IQ unchanged and cannot be combined with a fixed degree.
- `process(iq, cnr_db=..., normalized_clutter_width=...)` overrides the estimated
  CNR and width; beta still multiplies supplied width. Other non-None per-call
  radar/noise parameters override stored settings too.
- `radar.estimate_cnr(iq)` and `radar.select_order(iq)` expose diagnostics directly.

Check `result.status` and `result.diagnostics`: missing metadata or unusable
adaptive degrees return unchanged IQ as `unavailable`; nonpositive CNR or zero
width gives `bypass`. CNR outside 10–60 dB and widths beyond the simulation
range are flagged as extrapolations. Degrees are never silently clipped.

## Single-channel processing and clutter identification

This implementation processes one polarization channel per call. I and Q are
the two components of that channel, not the H and V polarizations. Hubbert's
dual-polarization procedure estimates CNR separately for H and V and uses the
greater CNR to select one common polynomial degree for both. That automatic
H/V pairing is not implemented here; callers must coordinate it themselves.

The clutter-identification steps used by full ADVANCE (CMD and the RHOHV test)
are also not included. The caller must decide which gates or dwells require
filtering before applying this filter.

## Interpolation

`power_spectrum(result.residual)` returns centered frequency in cycles per
pulse and `|FFT|²/N²` power bins. `interpolate_gap(power, order=result.order)`
estimates missing central power, leaving outside bins unchanged. It starts with
an edge-average fill and iterates a local Gaussian near zero mean velocity.
It returns corrected power, not reconstructed IQ or phase.

| Option | Default | Meaning |
| --- | --- | --- |
| `half_width` | automatic | Nr of bins interpolated: $2 \cdot \text{half\_width} + 1$ |
| `width_policy` | `"paper_table_if_available"` | Table B1 for N=64, degrees 2–19; analytical 1 dB criterion otherwise. `"response"` always uses the latter. |
| `edge_points` | `3` | Support bins per side |
| `velocity_threshold` | `0.2` | Absolute mean velocity / Nyquist threshold for Gaussian fitting |
| `tolerance` | `1e-6` | Relative gap-power convergence tolerance |
| `max_iterations` | `50` | Iteration limit |

Check interpolation `status` and `reason`: `gaussian` means convergence,
`linear` keeps the constant edge-average fill, `fallback` retains initialization
on failed fitting, and `unavailable` retains input when support is insufficient.
Convergence does not guarantee accurate weather recovery.

Based on Hubbert et al. (2021), DOI 10.1175/JTECH-D-20-0026.1, and Hubbert et al.
(2025), DOI 10.1175/JTECH-D-24-0029.1, Appendices A–B.

## AI assistance

AI was used to generate and verify code, including code review, numerical
checks, and example runs.
