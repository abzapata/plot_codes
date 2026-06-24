import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("accelerometer1.csv")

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

# ── Mean removal (eliminate DC / gravity offset) ───────────────────────────
ax_ac = ax - ax.mean()
ay_ac = ay - ay.mean()
az_ac = az - az.mean()

n = len(time)

# ── Figure 2 — Frequency domain ────────────────────────────────────────────
fig2, (ax_amp, ax_psd) = plt.subplots(2, 1, figsize=(12, 8))

# — Amplitude spectrum (FFT) —
freqs = np.fft.rfftfreq(n, d=dt)
for signal, label in [(ax_ac, "X"), (ay_ac, "Y"), (az_ac, "Z")]:
    amplitude = np.abs(np.fft.rfft(signal)) / n
    ax_amp.plot(freqs, amplitude, label=label, linewidth=0.8)

ax_amp.set_xlabel("Frequency (Hz)")
ax_amp.set_ylabel("Amplitude (m/s²)")
ax_amp.set_title("Amplitude Spectrum (mean removed)")
ax_amp.set_xlim(0, 100)
ax_amp.legend()
ax_amp.grid(True, alpha=0.3)

# — Power Spectral Density (Welch) —
for signal, label in [(ax_ac, "X"), (ay_ac, "Y"), (az_ac, "Z")]:
    f_welch, psd = welch(signal, fs=fs, nperseg=min(4096, n // 4))
    ax_psd.plot(f_welch, psd, label=label, linewidth=0.8)

ax_psd.set_xlabel("Frequency (Hz)")
ax_psd.set_ylabel("PSD ((m/s²)²/Hz)")
ax_psd.set_title("Power Spectral Density — Welch (mean removed)")
ax_psd.set_xlim(0, 100)
ax_psd.legend()
ax_psd.grid(True, alpha=0.3)

fig2.tight_layout()
plt.show()
