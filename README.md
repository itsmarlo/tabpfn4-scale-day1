# Prior Labs Advent Day 1: TabPFN-4 scale comparison

This compares a 100,000-row sample with the full available training pool from
Kaggle's [Playground Series S6E12 employee attrition dataset](https://www.kaggle.com/competitions/playground-series-s6e12/data).
The public training file has 699,689 rows. A fixed, stratified 10,000-row
holdout is reserved for evaluation, leaving 689,689 rows in the full training
pool. Both models predict exactly the same holdout. The `id` column is excluded.

TabPFN-4 runs through the Prior Labs hosted API with one estimator for both
sizes. This setting keeps the comparison within the available API token budget.
Fit and prediction times are measured separately with a monotonic clock. The
client is an Apple M5 MacBook Pro with 16 GB memory; Prior Labs does not expose
the server hardware, so the timings include network transfer and server time.

## Reproduce

1. Download `train.csv` from the linked Kaggle competition into `data/train.csv`.
2. Install Python 3.10+ and `pip install -r requirements.txt`.
3. Sign in with `autofit login`, or update `benchmark.py` to read your own
   `TABPFN_TOKEN`. The saved token stays local and is not included in results.
4. Preview API token quotes, then run:

```bash
python benchmark.py --data data/train.csv
python benchmark.py --data data/train.csv --execute
```

The script writes `benchmark-results.json` after each run. Predictions consume
Prior Labs API tokens. A fixed holdout and fixed seeds make the two AUC scores
directly comparable; they do not measure leaderboard performance. Runtime is
end-to-end from this client, not isolated accelerator compute time.

## Walkthrough video

[Watch the 62-second explainer](day1-explainer.mp4). It uses generated narration
and five result slides. To regenerate it on macOS, install Pillow and
`imageio-ffmpeg`, then run `python make_video.py`; the script uses the system
`say` voice. The narration is embedded in the script.

## Results

| Training rows | Holdout ROC AUC | Fit time | Predict time | Total | API tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 0.846076 | 5.84 s | 2.62 s | 8.46 s | 12,000 |
| 689,689 | **0.847415** | 20.11 s | 10.68 s | 30.79 s | 245,402 |

Using 6.90 times as many training rows raised ROC AUC by **0.001340** (unrounded
delta 0.0013398145) on the same holdout. The larger run took 3.64 times as long
end to end for fit plus prediction. API usage rose from 4,607,031 to 4,864,433
tokens, exactly the 257,402-token combined quote. See
`benchmark-results.json` for the precise measurements.

This is a small gain from one stratified split. It does not isolate the effect
of training size across other random samples or establish a private Kaggle
leaderboard gain. Prediction time includes network and hosted compute, and the
server accelerator is undisclosed. The result supports using more rows for this
task, while showing the extra runtime and API cost.
