# Handwritten Digit to Speech

A NumPy implementation of a backpropagation coursework experiment. A fully connected network takes a 28 × 28 MNIST image and predicts a 2,983-sample audio waveform at 4 kHz for the spoken digit.

![Handwritten test digits alongside predicted and reference audio waveforms](results/fig_waveforms.png)

## Results

Both runs used 10,000 training images, 2,000 test images, and 300 epochs. For each prediction, the closest of ten reference waveforms by squared distance determines the predicted digit. The accuracy below measures agreement with the MNIST labels under that rule.

| Run | Test accuracy | Test waveform MSE |
| --- | ---: | ---: |
| [Seed 0](results/seed-0.json) | 92.50% | 0.000754 |
| [Second initialization](results/second-run.json) | 91.75% | 0.000776 |

![Training cost and test accuracy for the seed 0 run](results/fig_training.png)

## Setup

Use Python 3.10 or newer. Create a virtual environment and install the dependencies.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```sh
python -m pip install -r requirements.txt
```

Supply these training inputs locally:

```text
data/
├── mnist/
│   └── mnist.npz
└── audio/
    ├── 0.wav
    ├── 1.wav
    ├── ...
    └── 9.wav
```

Use an MNIST archive with the arrays `x_train`, `y_train`, `x_test`, and `y_test`. Each WAV file should be a non-silent, mono, 16-bit PCM recording of its digit. The original recordings are required to reproduce the reported results. With your own recordings, the model can train and the resulting scores may differ.

## Train and plot

```sh
python digit2speech_bp.py data runs/seed-0 300 0
python make_figures.py runs/seed-0 runs/seed-0
```

Training writes `history.json` with per-epoch metrics and `results.npz` with the reference waveforms and predictions for the first 40 test images. The plotting command writes `fig_waveforms.png`. The archived seed 0 run took about 42 minutes on a CPU.

## Model

The network has layer widths `784 → 512 → 512 → 1024 → 2048 → 2983`. It uses sigmoid activations, Xavier-uniform initialization, and mini-batch gradient descent with batch size 100 and learning rate 0.1. The training script resamples the reference audio to 4 kHz, centers each clip in a fixed-length window, and scales its values to match the sigmoid output.

The experiment follows the Chapter 5 MATLAB lab on backpropagation. The Python code implements the forward and backward passes directly with NumPy.
