import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, resample

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("accelerometer4.csv")

time = df["Time (s)"].to_numpy()
ax   = df["Acceleration x (m/s^2)"].to_numpy()
ay   = df["Acceleration y (m/s^2)"].to_numpy()
az   = df["Acceleration z (m/s^2)"].to_numpy()

# Sampling rate from mean time step
dt = np.mean(np.diff(time))
fs = 1.0 / dt  # Hz

# ── Figure 1 — Time domain ──────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(12, 4))
ax1.plot(time, ax, label="X", linewidth=0.8)
ax1.plot(time, ay, label="Y", linewidth=0.8)
ax1.plot(time, az, label="Z", linewidth=0.8)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Acceleration (m/s²)")
ax1.set_title("Acceleration vs Time")
ax1.legend()
ax1.grid(True, alpha=0.3)
fig1.tight_layout()

# ── Window for frequency analysis ─────────────────────────────────────────
# Seconds from the END of the record to use for FFT and PSD.
# Set to None to use the full record.
window_duration = 20.0  # seconds

# Target sample rate for frequency analysis (Hz).
# Must be >= 2x the highest frequency of interest (Nyquist).
analysis_fs = 100.0  # Hz

if window_duration is not None and window_duration < time[-1] - time[0]:
    mask = time >= time[-1] - window_duration
    win_label = f"last {window_duration:.0f} s"
else:
    mask = np.ones(len(time), dtype=bool)
    win_label = "full record"

# Remove mean of the selected window (eliminates DC / gravity offset)
ax_ac = ax[mask] - ax[mask].mean()
ay_ac = ay[mask] - ay[mask].mean()
az_ac = az[mask] - az[mask].mean()
n_w = ax_ac.size

# Resample to analysis_fs (anti-aliasing is handled by scipy.signal.resample)
n_resampled = int(round(n_w * analysis_fs / fs))
ax_ac = resample(ax_ac, n_resampled)
ay_ac = resample(ay_ac, n_resampled)
az_ac = resample(az_ac, n_resampled)
dt_analysis = 1.0 / analysis_fs
nyquist = analysis_fs / 2

# ── Figure 2 — Frequency domain ────────────────────────────────────────────
fig2, (ax_amp, ax_psd) = plt.subplots(2, 1, figsize=(12, 8))

# — Amplitude spectrum (FFT) —
freqs = np.fft.rfftfreq(n_resampled, d=dt_analysis)
for signal, label in [(ax_ac, "X"), (ay_ac, "Y"), (az_ac, "Z")]:
    amplitude = np.abs(np.fft.rfft(signal)) / n_resampled
    ax_amp.plot(freqs, amplitude, label=label, linewidth=0.8)

ax_amp.set_xlabel("Frequency (Hz)")
ax_amp.set_ylabel("Acceletation (m/s²)")
ax_amp.set_title(f"Amplitude Spectrum — {win_label} @ {analysis_fs:.0f} Hz (mean removed)")
ax_amp.set_xlim(0, nyquist)
ax_amp.legend()
ax_amp.grid(True, alpha=0.3)

# — Power Spectral Density (Welch) —
for signal, label in [(ax_ac, "X"), (ay_ac, "Y"), (az_ac, "Z")]:
    f_welch, psd = welch(signal, fs=analysis_fs, nperseg=min(4096, n_resampled // 4))
    ax_psd.plot(f_welch, psd, label=label, linewidth=0.8)

ax_psd.set_xlabel("Frequency (Hz)")
ax_psd.set_ylabel("PSD ((m/s²)²/Hz)")
ax_psd.set_title(f"Power Spectral Density — Welch — {win_label} @ {analysis_fs:.0f} Hz (mean removed)")
ax_psd.set_xlim(0, nyquist)
ax_psd.legend()
ax_psd.grid(True, alpha=0.3)

fig2.tight_layout()
plt.show()
