# Variable Rate Speech Codec with Mamba-3

Mid term milestone (audio) of the project **"Neural Architecture for Variable Rate Video Compression using Mamba Architecture"**.

A neural speech codec for 16 kHz audio: a convolutional encoder and decoder with **Mamba-3** blocks written in plain PyTorch and a 16 codebook residual vector quantiser. **One trained model works at 4 bitrates** (6.4, 12.8, 19.2 and 25.6 kbit/s, that is 40× to 10× compression), just by keeping 4, 8, 12 or 16 codebooks. Trained without any GAN.

The full report (theory of Mamba-1, Mamba-2 and Mamba-3, the codec, training and results) is in [`report/Mamba_Codec_Final_Report.pdf`](report/Mamba_Codec_Final_Report.pdf).

## Results

**Main result: LibriTTS `test-clean`**, 37 speakers that the training never touched (73 clips of up to 30 s, 36.5 min). Mean ± 95% confidence interval over speakers, bitrates are measured from the real files.

| Codec | kbit/s | Compression | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ | LSD (dB) ↓ |
|---|---|---|---|---|---|---|
| **My codec, 4 codebooks** | **6.41** | **40×** | **3.16 ± 0.09** | **0.938 ± 0.004** | **10.0 ± 0.9** | **7.27 ± 0.15** |
| MP3 8k | 8.09 | 32× | 1.54 ± 0.08 | 0.854 ± 0.006 | 9.3 ± 1.2 | 21.5 ± 0.8 |
| Opus 6k | 6.26 | 41× | 2.24 ± 0.07 | 0.914 ± 0.004 | 4.9 ± 1.0 | 14.8 ± 0.7 |
| **My codec, 8 codebooks** | **12.81** | **20×** | **3.76 ± 0.07** | **0.967 ± 0.003** | **13.4 ± 0.9** | **6.45 ± 0.14** |
| MP3 16k | 16.11 | 16× | 2.28 ± 0.13 | 0.968 ± 0.002 | 13.3 ± 1.1 | 15.4 ± 0.7 |
| Opus 12k | 12.08 | 21× | 3.98 ± 0.04 | 0.974 ± 0.002 | 11.3 ± 0.9 | 6.06 ± 0.13 |

Paired Wilcoxon tests over speakers, **Holm corrected over all 40 comparisons** (10 codec pairs × 4 metrics):

- At **40×** my codec is significantly better than MP3 8k on all 4 metrics, with about 21% fewer bits (6.41 vs 8.09 kbit/s). It also beats Opus 6k on all 4 (about the same bits, 6.41 vs 6.26).
- At **20×** it is significantly better than MP3 16k in PESQ and LSD with 20% fewer bits; for STOI and SI-SDR **no significant difference was detected** (Holm p = 0.81 for both).
- In PESQ it beats MP3 at every bitrate. Opus is better from about 12 kbit/s, and **Opus 24k (23.45 kbit/s) beats my 16 codebooks (25.61 kbit/s) on all 4 metrics with fewer bits**. Not every pair gives the other codec more bits: Opus 6k, MP3 24k and Opus 24k all have fewer bits than the setting of mine they are compared with.
- Wiping the Mamba state at every frame lowered PESQ in all 72 paired comparisons (12 speakers × 3 bitrates × 2 reset types, mean drops 0.34–0.50), so the trained codec relies on its state. I didn't train a separate codec without Mamba, so how much Mamba itself adds over a convolution of the same size is not measured.
- PESQ (via a differentiable approximation) and SI-SDR are part of the training loss, so they are not fully independent judges. When I played the decoded audio, my codec sounded as good as MP3 while using fewer bits.

**Supplementary: all 76 speakers excluded from training** (`test-clean` + 39 `dev-clean`, 149 clips, 74.2 min) give the same numbers within the confidence intervals. With Holm correction only one verdict differs from `test-clean`: SI-SDR of 12 codebooks vs MP3 24k, where MP3 becomes significantly better (Holm p = 0.006). The 16 codebooks vs MP3 24k SI-SDR result is not significant on either set (on all 76 speakers the raw p = 0.0185 becomes Holm p = 0.0555).

Files in [`results/eval_76_speakers/`](results/eval_76_speakers/):
- `comparison_holm_test_clean.csv`: the main significance tests (raw and Holm p-values),
- `comparison_holm_all_76.csv`: the same on all 76 speakers,
- `results_by_split.csv`: means per split (the `test-clean` rows are the main table above),
- `results.csv`, `comparison.csv`: all 76 speakers, from the original run (raw p-values only),
- `per_segment.csv`: every clip, codec and metric, so all of the above can be recomputed.

**Which notebook made which file.** The Kaggle evaluation run (`Mamba_YRF_Codec_eval_many_speakers.ipynb`) made `per_segment.csv`, `results.csv`, `results_by_split.csv`, `comparison.csv` (plain Wilcoxon tests, no correction) and `rate_quality_large.png`. After that run, `notebooks/holm_from_saved_results.ipynb` read the saved `per_segment.csv` and `results_by_split.csv` and made the two Holm CSVs and `rate_quality_test_clean.png`; it needs only numpy, pandas, scipy and matplotlib and runs in a few seconds, so anyone can redo the tests.

**Two compression ratios.** The `compression` column in `results.csv` is source WAV file bytes ÷ coded file bytes, so it includes the 44-byte WAV header. The report, the tables above and the plot axes use 256 kbit/s ÷ measured bitrate (16-bit PCM payload). The difference is tiny but it can change the last digit: Opus 32k is 8.25 and shows as 8.3× from the CSV field and 8.2× in the report.

**Note on the executed runs.** All scores come from one evaluation run on Kaggle, saved with its outputs in `notebooks/runs/`. That run used plain Wilcoxon tests without a correction, which is why its `comparison.csv` still calls 16 codebooks vs MP3 24k in SI-SDR a win for my codec (raw p = 0.0185); after the Holm correction it is not significant. The Holm correction and the test-clean view were added afterwards in the separate Holm notebook, whose executed Kaggle run is also in `notebooks/runs/`. The eval notebook in the repository is the same code as the executed run, except for changes that do not affect any result: it finds `model/best.pt` from the repository, writes each run to a new folder, refuses to export tables when a clip or metric is missing, labels skipped tests in the quick demo, and has corrected description text and two corrected printed messages (the PESQ install message and the clip count line). Run on the same data it gives the same `results.csv`, `results_by_split.csv` and `comparison.csv` as the executed run. The training notebook has exactly the same code as its executed run (`notebooks/runs/notebook2cf91100ac.ipynb`); only description text left from earlier versions was corrected afterwards. It now describes the loss correctly and says that validation every 2,500 steps only tracks progress (the final checkpoint is used, `SELECT_BY = "last"`), that only `mamba3` is trained, and that 37 of the 39 `test-clean` speakers have enough audio for a test segment.

![rate-quality on test-clean](results/eval_76_speakers/rate_quality_test_clean.png)

## Model

| | |
|---|---|
| audio | 16 kHz mono, 200 frames/s (stride 4·4·5 = 80 samples) |
| encoder / decoder | conv stages 32 → 64 → 128 → 256 channels with dilated residual units (decoder in reverse, 256 → 128 → 64 → 32), repeat-and-convolve upsampling. The checkpoint stores `channels=(32, 64, 128)` and `width=256` separately; the code appends the width as the last stage |
| sequence model | 2 Mamba-3 blocks per side (width 256, 16 heads, state 8, trapezoidal update, rotating state) |
| quantiser | residual VQ, 16 codebooks × 256 entries (8 bits), EMA updates, quantiser dropout |
| parameters | 3.7 M (`model/best.pt`) |
| loss | waveform L1 + MSE, spectral convergence, fine log STFT, complex STFT (+ above 2 kHz), mel, differentiable PESQ, SI-SDR, commitment. **No GAN.** |
| file format | `.mrv`: 28 byte header + bit packed indices |

## Data

[LibriTTS](https://www.openslr.org/60/) (read English speech, resampled from 24 kHz to 16 kHz). The splits are separated by speaker, so test speakers are never heard in training.

| use | split | speakers | audio |
|---|---|---|---|
| training | `train-clean-100` (all) + 45% of the speakers of `train-clean-360` (seeded hash) | 665 | 140.8 h |
| validation | `dev-clean`, 2 clips of 2 s per speaker (progress prints only) | 40 | 80 clips |
| test, main | `test-clean`, up to 2 segments of 30 s per speaker | 37 | 36.5 min |
| test, supplementary | `test-clean` + `dev-clean` | 76 | 74.2 min |

The notebooks download the data from openslr by themselves.

## Repository

```
notebooks/
  Mamba_YRF_Codec_full_training_many_speakers.ipynb   trains the codec from scratch and runs a first test
  Mamba_YRF_Codec_eval_many_speakers.ipynb            loads the trained model, full test with statistics
  holm_from_saved_results.ipynb                       Holm corrected significance tests + test-clean figure from the saved results (seconds, no GPU)
  runs/notebook2cf91100ac.ipynb                       executed Kaggle training run (outputs and logs)
  runs/notebookfb035ae459.ipynb                       executed Kaggle evaluation run (outputs and logs)
  runs/holm_from_saved_results_kaggle_run.ipynb      executed Kaggle run of the Holm notebook (outputs)
model/best.pt                                         trained model (step 75,000)
results/training_run/                                 training curve, state reset test, figures
results/eval_76_speakers/                             test results, significance tests, figures
report/                                               final report (PDF)
```

## Quick demo with the pretrained model (about 10 minutes)

This only runs the evaluation, no training. It uses the model in `model/best.pt`.

1. Clone the repo and install the requirements and FFmpeg (see below).
2. Open `notebooks/Mamba_YRF_Codec_eval_many_speakers.ipynb` (from the repo root or from `notebooks/`, both work: the notebook looks for `model/best.pt` and `../model/best.pt` first).
3. In the settings cell set
   ```python
   EVAL_SPLITS = ("test-clean",)
   MAX_SEGMENTS = 6
   ```
4. Run all. It downloads `test-clean` (about 1.2 GB), codes 6 clips with my codec and the baselines, and writes the tables to a new folder for each run, `codec_results/eval_large/<date-time>/`. These 6 clips come from only 3 speakers, so the significance tests are skipped and labelled "test skipped: insufficient paired speakers". This is just to check that everything works.

On Kaggle: upload the notebook, upload `model/best.pt` as a dataset and attach it (the notebook finds any `best.pt` under `/kaggle/input`), turn Internet on, and run. A GPU is optional for the demo.

## Full reproduction (Kaggle)

1. **Training.** Create a notebook from `notebooks/Mamba_YRF_Codec_full_training_many_speakers.ipynb`. Settings: Accelerator **GPU** (T4), Internet **on**. **Save Version → Save & Run All**. About 9.5 h: 55 min data download and conversion, 8.1 h training (75,000 steps, 0.388 s/step), then a first test. Results are zipped as `codec_results_final_many.zip`. If the session stops, attach the output as input and run again, it continues from `last.pt`.
2. **Evaluation.** Create a notebook from `notebooks/Mamba_YRF_Codec_eval_many_speakers.ipynb`, attach the training run's output (or `model/best.pt` as a dataset) as input, keep the default settings (`test-clean` + `dev-clean`, all segments) and run it (about 1.5 h on a T4). In this full mode the notebook stops before exporting the tables if any codec setting is missing a clip or has a missing headline metric.
3. **Significance tests.** Run `notebooks/holm_from_saved_results.ipynb` on CPU. It reads an evaluation's `per_segment.csv` and `results_by_split.csv` and writes the Holm corrected tests for `test-clean` (main result) and all 76 speakers, plus the test-clean figure. Where it reads from decides what it analyses, and it prints the file it is reading, so check that line:
   - **Published benchmark:** with only Internet on (nothing attached), it clones this repository and reproduces the committed results in `results/eval_76_speakers/`. Run locally from the repository, it also reads that folder.
   - **Your new run from step 2:** attach that run's output as an input (*Add Input → Your Work → the step 2 notebook*), or upload its `per_segment.csv` and `results_by_split.csv` as a dataset. Inputs under `/kaggle/input` are searched before any GitHub clone, so the attached run is the one analysed. Attach only one run, so there is only one `per_segment.csv` to find.

The speakers, validation clips and test segments come from a fixed seed (11), so the data sets are identical on every run.

## Requirements

See [`requirements.txt`](requirements.txt). FFmpeg is needed for the MP3, AAC, Opus and Ogg Vorbis baselines.
