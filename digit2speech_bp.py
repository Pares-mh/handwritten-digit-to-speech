"""Handwritten digit -> speech convertor trained by back-propagation.

NumPy replica of the course's lab5.m / fc.m / bc.m (Chapter 5, slides 68-76):
network 784-512-512-1024-2048-2983, sigmoid in every layer, no bias,
Xavier-uniform initialisation, mean-square-error cost, mini-batch SGD
(learning rate 0.1, batch 100).
"""
import sys, time, json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

DATA = sys.argv[1]             # folder holding mnist/mnist.npz and audio/0.wav..9.wav
OUT = Path(sys.argv[2])        # folder for results
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(SEED)

# ---------- data ----------
m = np.load(f"{DATA}/mnist/mnist.npz")
n_train, n_test = 10000, 2000
X_train = (m["x_train"][:n_train].reshape(n_train, -1).T / 255.0).astype(np.float32)   # 784 x 10000
y_train = m["y_train"][:n_train]
X_test = (m["x_test"][:n_test].reshape(n_test, -1).T / 255.0).astype(np.float32)       # 784 x 2000
y_test = m["y_test"][:n_test]

AUDIO_LEN, RATE = 2983, 4000
audio = np.zeros((AUDIO_LEN, 10), np.float32)
for d in range(10):
    sr, s = wavfile.read(f"{DATA}/audio/{d}.wav")
    s = s.astype(np.float64) / 32768.0
    s = resample_poly(s, RATE, sr)                 # 8 kHz -> 4 kHz
    s = s / np.max(np.abs(s))                      # peak-normalise to [-1, 1]
    if len(s) >= AUDIO_LEN:                        # centre crop / zero pad to 2983
        o = (len(s) - AUDIO_LEN) // 2; s = s[o:o + AUDIO_LEN]
    else:
        o = (AUDIO_LEN - len(s)) // 2; s = np.pad(s, (o, AUDIO_LEN - len(s) - o))
    audio[:, d] = s
audio = (audio + 1) / 2                            # map to [0, 1] like lab5.m

# ---------- network ----------
sizes = [784, 512, 512, 1024, 2048, 2983]
fan_in = [784 + 512, 512, 512, 1024, 2048]        # lab5.m layer 1 also takes a zero 512-dim internal input
sigm = lambda s: 1.0 / (1.0 + np.exp(-s))
W = [((rng.random((sizes[l + 1], sizes[l])) * 2 - 1) *
      np.sqrt(6 / (sizes[l + 1] + fan_in[l]))).astype(np.float32) for l in range(5)]

def forward(x):
    a = [x]
    for w in W:
        a.append(sigm(w @ a[-1]))                  # fc.m: z = w*[x;a], a = f(z)
    return a

alpha, batch = 0.1, 100
J_batch, J_epoch, test_mse, test_acc = [], [], [], []

def evaluate():
    out = forward(X_test)[-1]
    mse = float(np.mean((out - audio[:, y_test]) ** 2))
    # which of the ten standard waveforms is the output closest to?
    d = ((out[:, None, :] - audio[:, :, None]) ** 2).sum(0)   # 10 x n_test
    acc = float(np.mean(d.argmin(0) == y_test))
    return mse, acc, out

t0 = time.time()
for ep in range(1, EPOCHS + 1):
    ind = rng.permutation(n_train)
    for k in range(n_train // batch):
        idx = ind[k * batch:(k + 1) * batch]
        y = audio[:, y_train[idx]]
        a = forward(X_train[:, idx])
        J_batch.append(float(0.5 / batch * np.sum((a[-1] - y) ** 2)))
        delta = (a[-1] - y) * a[-1] * (1 - a[-1])                  # output-layer delta
        for l in range(4, -1, -1):
            gw = delta @ a[l].T / batch
            if l > 0:
                delta = (W[l].T @ delta) * a[l] * (1 - a[l])       # bc.m
            W[l] -= alpha * gw
    J_epoch.append(float(np.mean(J_batch[-(n_train // batch):])))
    mse, acc, _ = evaluate()
    test_mse.append(mse); test_acc.append(acc)
    print(f"{ep}/{EPOCHS} epochs: J={J_epoch[-1]:.4f} test MSE={mse:.5f} "
          f"test acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

mse, acc, out = evaluate()
OUT.mkdir(parents=True, exist_ok=True)
np.savez(f"{OUT}/results.npz", J_epoch=J_epoch, test_mse=test_mse, test_acc=test_acc,
         out=out[:, :40], y_test=y_test[:40], X_test=X_test[:, :40], audio=audio)
json.dump({"J_epoch": J_epoch, "test_mse": test_mse, "test_acc": test_acc},
          open(f"{OUT}/history.json", "w"))
