# Variable Rate Speech Codec with Mamba-3

Stage 1 (audio) of the project **"Neural Architecture for Variable Rate Video Compression using Mamba Architecture"**.

A neural speech codec for 16 kHz audio: a convolutional encoder and decoder with our own **Mamba-3** blocks and a 16 codebook residual vector quantiser. **One trained model works at 4 bitrates** (6.4, 12.8, 19.2 and 25.6 kbit/s, that is 40× to 10× compression), just by keeping 4, 8, 12 or 16 codebooks. Trained without any GAN.

The full report (theory of Mamba-1, Mamba-2 and Mamba-3, the codec, training and results) is in [`report/Mamba_Codec_Final_Report.pdf`](report/Mamba_Codec_Final_Report.pdf).

## Results

Tested on **76 speakers never used in training** (LibriTTS `test-clean` + `dev-clean`, 149 clips of up to 30 s, 74.2 min). Mean ± 95% confidence interval over speakers.

| Codec | kbit/s | Compression | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ | LSD (dB) ↓ |
|---|---|---|---|---|---|---|
| **Ours, 4 codebooks** | **6.4** | **40×** | **3.16 ± 0.06** | **0.938 ± 0.003** | **10.3 ± 0.6** | **7.30 ± 0.11** |
| MP3 8k | 8.1 | 32× | 1.58 ± 0.05 | 0.854 ± 0.004 | 9.7 ± 0.7 | 21.2 ± 0.6 |
| Opus 6k | 6.3 | 41× | 2.25 ± 0.05 | 0.913 ± 0.003 | 5.2 ± 0.6 | 14.5 ± 0.5 |
| **Ours, 8 codebooks** | **12.8** | **20×** | **3.75 ± 0.06** | **0.967 ± 0.002** | **13.6 ± 0.6** | **6.48 ± 0.11** |
| MP3 16k | 16.1 | 16× | 2.35 ± 0.09 | 0.968 ± 0.001 | 13.6 ± 0.7 | 15.2 ± 0.5 |
| Opus 12k | 12.1 | 21× | 3.96 ± 0.04 | 0.974 ± 0.001 | 11.6 ± 0.6 | 6.06 ± 0.09 |

- At **40×** our codec is significantly better than MP3 (and Opus 6k) on all 4 metrics, with about 20% fewer bits than MP3.
- At **20×** it is much better than MP3 in PESQ and spectral distance, and statistically equal in STOI and SI-SDR.
- In PESQ it beats MP3 at every bitrate. Opus is still better from about 12 kbit/s.
- Wiping the Mamba state at every frame costs about 0.4 PESQ, so the model really uses its memory.

All numbers: [`results/eval_76_speakers/`](results/eval_76_speakers/) (`results.csv`, `comparison.csv` with the Wilcoxon tests, `results_by_split.csv`, `per_segment.csv`).

![rate-quality](results/eval_76_speakers/rate_quality_large.png)

## Model

| | |
|---|---|
| audio | 16 kHz mono, 200 frames/s (stride 4·4·5 = 80 samples) |
| encoder / decoder | conv stages 32 → 64 → 128 channels with dilated residual units, repeat-and-convolve upsampling |
| sequence model | 2 Mamba-3 blocks per side (width 256, 16 heads, state 8, trapezoidal update, rotating state) |
| quantiser | residual VQ, 16 codebooks × 256 entries (8 bits), EMA updates, quantiser dropout |
| parameters | 3.7 M (`model/best.pt`, 16 MB) |
| loss | waveform L1 + MSE, spectral convergence, fine log STFT, complex STFT (+ above 2 kHz), mel, differentiable PESQ, SI-SDR, commitment. **No GAN.** |
| file format | `.mrv`: 28 byte header + bit packed indices |

## Data

[LibriTTS](https://www.openslr.org/60/) (read English speech, resampled from 24 kHz to 16 kHz). The splits are separated by speaker, so test speakers are never heard in training.

| use | split | speakers | audio |
|---|---|---|---|
| training | `train-clean-100` (all) + 45% of the speakers of `train-clean-360` (seeded hash) | 665 | 140.8 h |
| validation | `dev-clean`, 2 clips of 2 s per speaker | 40 | 80 clips |
| test | `test-clean` + `dev-clean`, up to 2 segments of 30 s per speaker | 76 | 74.2 min |

The notebooks download the data from openslr automatically.

## Repository

```
notebooks/
  full_training_many_speakers.ipynb   trains the codec from scratch and runs a first test
  eval_many_speakers.ipynb            loads the trained model, 76 speaker test with statistics
  runs/                               the executed Kaggle runs with all outputs and logs
model/best.pt                         trained model (step 75,000)
results/training_run/                 results, training curve, state reset test, figures
results/eval_76_speakers/             main results, significance tests, figure
report/                               final report (PDF)
```

## How to run (Kaggle)

1. Create a notebook and upload `notebooks/full_training_many_speakers.ipynb`.
2. Settings: Accelerator **GPU** (T4), Internet **on**.
3. **Save Version → Save & Run All**. About 9.5 h: 55 min data download and conversion, 8.1 h training (75,000 steps, 0.388 s/step), then the test. Results are zipped as `codec_results_final_many.zip`. If the session stops, attach the output as input and run again, it continues from `last.pt`.
4. For the 76 speaker evaluation, upload `notebooks/eval_many_speakers.ipynb`, attach the training run's output (or this repo's `model/best.pt`) as input, and run it (about 1.5 h).

The speakers, validation clips and test segments come from a fixed seed (11), so the data sets are identical on every run.

## Requirements

See [`requirements.txt`](requirements.txt). FFmpeg is needed for the MP3, AAC, Opus and Ogg Vorbis baselines.
