# Day 1: what do more rows buy TabPFN-4 on employee attrition?

**Result:** On [Kaggle Playground S6E12 employee attrition](https://www.kaggle.com/competitions/playground-series-s6e12/data), TabPFN-4 beat TabPFN-3.5 on every matched holdout at both 100,000 and 689,689 training rows. The AUC gap was small. At 689,689 rows, TabPFN-4 took **27.0 s** versus **152.4 s** for 3.5 on average end to end, while its quoted API usage was twice as high. Both models can see this whole training pool. This experiment compares quality and runtime **within their shared capacity**; it does not demonstrate TabPFN-4's larger context limit.

![Paired AUC gaps and full-row runtime](day1-comparison.svg)

## Setup

The public file has 699,689 rows. For each of three seeds (42, 43, 44), we reserve a stratified 10,000-row holdout, leaving 689,689 training rows. We then draw a stratified 100,000-row sample from that pool. For each seed, both model versions see identical features and training rows at a given size and predict the same held-out rows. The row ID is dropped; 27 original features remain. We use one estimator, no feature engineering, and ROC AUC. All runs used `tabpfn-client` 0.11.4 and the Prior Labs hosted API.

The client was an Apple M5 MacBook Pro with 16 GB unified memory. Server hardware is undisclosed. `time.perf_counter()` measures fit and prediction separately from the client, including upload, network, queueing and server time. These are **not accelerator-only timings**. API credits come from the service's quotes and the account meter; the 12-run meter change was **1,170,309 credits**, matching the sum of quotes. That meter could include unrelated account activity, though none is apparent in this interval.

## Results

Means across three paired seeds; full results and each timing are in [benchmark-results-v2.json](benchmark-results-v2.json).

| Model | Training rows | Mean holdout AUC | Mean fit | Mean predict | Mean total | Quoted credits per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TabPFN-3.5 | 100,000 | 0.834066 | 4.81 s | 6.52 s | 11.33 s | 10,000 |
| TabPFN-3.5 | 689,689 | 0.835845 | 16.80 s | 135.64 s | 152.44 s | 122,701 |
| TabPFN-4 | 100,000 | 0.834904 | 4.36 s | 2.80 s | 7.16 s | 12,000 |
| TabPFN-4 | 689,689 | 0.836794 | 15.34 s | 11.64 s | 26.98 s | 245,402 |

At 100k rows, the mean TabPFN-4 minus 3.5 AUC gap was **+0.000838**. At 689,689 rows, it was **+0.000950**. Going from 100k to 689,689 raised mean AUC by **0.001778** for 3.5 and **0.001890** for 4. The full-row 4 run was **5.65× faster** end to end than 3.5 here, with **2.00×** the quoted credits (245,402 versus 122,701 per run). This is a trade-off, not a universal speed claim.

| Seed | 3.5 at 100k | 4 at 100k | 3.5 at 689,689 | 4 at 689,689 | Full-row 4 − 3.5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.844364 | 0.846076 | 0.847088 | 0.847415 | +0.000327 |
| 43 | 0.828115 | 0.828800 | 0.829183 | 0.831087 | +0.001904 |
| 44 | 0.829720 | 0.829836 | 0.831263 | 0.831881 | +0.000618 |

AUC varies substantially between holdout seeds, so the small score gaps deserve caution. Three splits are a useful check, not a confidence interval or a private leaderboard result. The Kaggle data are synthetic; this does not establish a real-world attrition decision benefit. The original seed-42-only experiment remains in [benchmark-results.json](benchmark-results.json).

## Rerun

1. Download `train.csv` from the [competition data page](https://www.kaggle.com/competitions/playground-series-s6e12/data) into `data/train.csv`.
2. Use Python 3.11–3.13 and install `pip install -r requirements.txt`.
3. Set `TABPFN_TOKEN` or run `autofit login`. The token stays local.
4. **One command runs the complete 12-case comparison** and resumes completed cases if interrupted:

```sh
python benchmark.py --data data/train.csv --execute
```

To preview credit quotes without fitting or changing saved results, omit `--execute`. The script saves each completed case atomically in `benchmark-results-local.json`; if that file exists with the same data hash and setup, rerunning skips completed cases. The published `benchmark-results-v2.json` stays intact. Use `--client-hardware` to record your client hardware in a new run. Use a new `--output` path for a fresh timing run. The data are excluded from Git, but their SHA-256 is recorded in the results so readers can verify they used the same CSV. Calls use API credits; quotes total 1,170,309 for these 12 cases.

## Video and figure

[Watch the updated 63-second explainer](day1-explainer-v2.mp4) for the paired version comparison and plot. The [original video](day1-explainer.mp4) covers only the first seed-42 TabPFN-4 size test. To regenerate the published figure, use `python plot_results.py`. For a new local run, use `python plot_results.py --results benchmark-results-local.json`. On macOS, install Pillow and `imageio-ffmpeg` and run `python make_video_v2.py` to regenerate the narrated video; it uses the system `say` voice.
