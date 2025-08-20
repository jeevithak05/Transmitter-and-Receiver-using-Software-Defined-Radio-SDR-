# Transmitter-and-Receiver-using-Software-Defined-Radio-SDR-
This project focuses on designing and implementing a basic wireless communication system using Software Defined Radio (SDR) technology.
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter

# Parameters
fs = 100000          # Sampling frequency (Hz)
fc = 20000           # Carrier frequency (Hz)
fm = 200             # Message frequency (Hz)
kf = 50              # Frequency sensitivity (modulation index control)
t = np.arange(0, 0.05, 1/fs)  # Time axis (50 ms)

# Message Signal (Audio input simulation)
Am = 1
m = Am * np.cos(2 * np.pi * fm * t)  

# FM Modulation
integral_m = np.cumsum(m) / fs
s = np.cos(2 * np.pi * fc * t + 2 * np.pi * kf * integral_m)

# FM Demodulation (Differentiation + Envelope detection)
diff = np.diff(s)  # Differentiate
demod = np.abs(diff)

# Low-pass filter for demodulated signal
def butter_lowpass_filter(data, cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = lfilter(b, a, data)
    return y

demod_filtered = butter_lowpass_filter(demod, 2000, fs)

# Plot results
plt.figure(figsize=(12,8))

plt.subplot(3,1,1)
plt.plot(t, m)
plt.title("Message Signal (Audio input)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.subplot(3,1,2)
plt.plot(t, s)
plt.title("FM Modulated Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.subplot(3,1,3)
plt.plot(t[1:], demod_filtered)
plt.title("Demodulated Signal (Recovered Message)")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()
