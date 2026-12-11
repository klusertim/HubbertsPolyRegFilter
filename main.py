"""Run a synthetic IQ example: python main.py.

Replace the radar settings and synthetic samples with your own IQ dwell.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from hubberts_polyregfilter import (
    Radar, RegressionFilter, interpolate_gap, power_spectrum,
)


def plot_result(result, radar, interpolation):
    """Compare the input, polynomial fit, and residual in both domains."""
    time_ms = np.arange(result.samples.size) / radar.prf_hz * 1000
    signals = (
        ("Input", result.samples, "black", "-"),
        ("Polynomial fit", result.fitted, "tab:orange", "--"),
        ("Residual", result.residual, "tab:blue", "-"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, component, title in zip(axes[0], (np.real, np.imag), ("I", "Q")):
        for label, samples, color, style in signals:
            ax.plot(time_ms, component(samples), label=label, color=color,
                    linestyle=style)
        ax.set(title=f"{title} component", xlabel="Time (ms)",
               ylabel="Amplitude (raw IQ units)")

    # Complex IQ spectra retain Doppler sign; use the same power scaling/floor.
    spectra = [power_spectrum(samples) for _, samples, _, _ in signals]
    frequency_hz = spectra[0][0] * radar.prf_hz
    floor = max(float(spectra[0][1].max()) * 1e-10, np.finfo(float).tiny)

    def power_db(power):
        return 10 * np.log10(np.maximum(power, floor))

    for (label, _, color, style), (_, power) in zip(signals, spectra):
        axes[1, 0].plot(frequency_hz, power_db(power), label=label, color=color,
                        linestyle=style)
    axes[1, 0].set_title("Complex IQ spectra: input, fit, and residual")
    axes[1, 1].plot(frequency_hz, power_db(spectra[2][1]),
                    label="Residual", color="tab:blue")
    axes[1, 1].plot(frequency_hz, power_db(interpolation.corrected),
                    label="Interpolated residual power", color="tab:green",
                    linestyle="--")
    gap_edge_hz = (interpolation.half_width + 0.5) * radar.prf_hz / result.samples.size
    axes[1, 1].axvspan(-gap_edge_hz, gap_edge_hz, color="grey", alpha=0.15,
                       label="Interpolation gap")
    axes[1, 1].set_title("Residual spectrum before and after interpolation")
    axes[1, 1].sharey(axes[1, 0])
    for ax in axes[1]:
        ax.set(xlabel="Doppler frequency (Hz)",
               ylabel="Bin power (dB re 1 raw IQ unit²)",
               xlim=(-radar.prf_hz / 2, radar.prf_hz / 2))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Polynomial regression filter — degree {result.order}")
    output = Path(__file__).resolve().parent / "plots" / "filter_example.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"Figure saved to: {output}")
    plt.show()


def main():
    # Illustrative settings; use the values for your radar and IQ scaling.
    radar = Radar(
        prf_hz=1000.0,
        wavelength_m=0.032,
        scan_rate_deg_per_second=12.0,
        noise_power=1.0,  # Full-band complex receiver-noise power in raw IQ units².
    )

    # or with calibration, for our magnetron radar as example
    # radar = Radar.from_calibration(
    #   prf_hz=1500,
    #   wavelength_m=299792458 / 9.48e9,
    #   scan_rate_deg_per_second=10.5,
    #   noise_floor_dbm=-107,
    #   calibration_db=-123,
    # )
    

    # One range gate, 64 consecutive pulse samples: trend + tone + noise.
    n = np.arange(64)
    rng = np.random.default_rng(0)
    noise = np.sqrt(radar.noise_power / 2) * (
        rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size)
    )
    iq = 10 + 0.02*n + 2*np.exp(2j*np.pi*0.125*n) + noise

    # CNR and polynomial degree are calculated automatically for this dwell.
    result = RegressionFilter(radar=radar, beta=1.0).process(iq)
    print(f"Filter: {result.status}")
    print(f"Estimated CNR: {result.diagnostics.cnr_db:.2f} dB")
    print(f"Polynomial degree: {result.order}")
    if result.status != "filtered":
        print(f"Reason: {result.diagnostics.reason}")
        return

    # result.residual contains filtered complex IQ; result.fitted is the trend.
    frequency, power = power_spectrum(result.residual)
    interpolation = interpolate_gap(power, order=result.order)
    corrected_power = interpolation.corrected  # Corrected power spectrum, not IQ.
    print(f"Interpolation: {interpolation.status} ({interpolation.reason})")
    print(f"Residual power: {power.sum():.3f}")
    print(f"Interpolated power: {corrected_power.sum():.3f}")
    plot_result(result, radar, interpolation)


if __name__ == "__main__":
    main()
