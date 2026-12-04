"""Result figures for the digit -> speech BP network (reads results.npz from digit2speech_bp.py)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
r = np.load(f"{RES}/results.npz")
out, y_test, X, audio = r["out"], r["y_test"], r["X_test"], r["audio"]
words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# one test example per digit 0-9 taken from the first 40 test images
picks = []
for d in range(10):
    hit = np.where(y_test == d)[0]
    if len(hit):
        picks.append(int(hit[0]))
picks = picks[:6]

t = np.arange(audio.shape[0]) / 4000.0
fig, axes = plt.subplots(len(picks), 2, figsize=(7.2, 1.25 * len(picks)),
                         gridspec_kw={"width_ratios": [1, 7]})
for row, i in enumerate(picks):
    d = int(y_test[i])
    axes[row, 0].imshow(X[:, i].reshape(28, 28), cmap="gray_r")
    axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])
    ax = axes[row, 1]
    ax.plot(t, audio[:, d] * 2 - 1, color="#9aa0a6", lw=0.8, label="target speech")
    ax.plot(t, out[:, i] * 2 - 1, color="#1a5fb4", lw=0.6, label="network output")
    ax.set_xlim(0, t[-1]); ax.set_ylim(-1.05, 1.05)
    ax.text(0.005, 0.86, f'test image {i + 1}: "{words[d]}"', transform=ax.transAxes, fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if row < len(picks) - 1:
        ax.set_xticklabels([])
axes[-1, 1].set_xlabel("time (s)", fontsize=8)
axes[0, 1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
fig.suptitle("Network output (blue) traces the target speech waveform (grey) for unseen test digits",
             fontsize=9, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(f"{OUT}/fig_waveforms.png", dpi=200)
print("saved", picks)
