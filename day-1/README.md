# Day 1 — TalkingData click attribution at scale

I chose the third Prior Labs Advent of TabPFN-4 challenge: study how accuracy and runtime change as training data grows, and compare how different models use larger samples. For the experiment, I used Kaggle’s TalkingData AdTracking Fraud Detection competition. Despite the competition title, `is_attributed` means that a click was attributed to an app download; it is not a verified fraud label.

## Question and comparison

I compared TabPFN-4 through Prior Labs’ hosted API with LightGBM and XGBoost running locally on my Mac. I measured ROC-AUC, average precision (the PR-AUC summary used here), runtime, and peak local process memory at several training sizes. TabPFN-4 ran remotely, so the local memory measurement does not describe the Prior Labs server.

## Data handling and validation design


I used `click_time` to create hour-of-day sine and cosine features and a day index. I excluded `attributed_time`, which can reveal the outcome, and excluded the raw timestamp and target from model inputs. The optional Kaggle test supplement has no target labels, so I did not use it for validation.

I used selected earlier CSV blocks as training candidates and selected later blocks as validation. The notebook checks that the latest selected training timestamp precedes the earliest selected validation timestamp. This is a bounded, block-based chronological holdout, not an exact split across all rows in the full file. With a fixed random seed, I shuffled the training candidates and retained nested samples, so smaller training sizes are prefixes of the same sample. Each completed run used the same 500,000-row future validation sample.

## Results so far

The table below comes from `results/day-1/experiment_results.csv`. Each model and sample size has one completed run. Total runtime includes fitting and prediction.

| Model | Training rows | ROC-AUC | Average precision | Total runtime (seconds) |
| --- | ---: | ---: | ---: | ---: |
| TabPFN-4 API | 100,000 | 0.9423 | 0.4569 | 30.31 |
| TabPFN-4 API | 500,000 | 0.9534 | 0.4883 | 80.04 |
| TabPFN-4 API | 1,000,000 | 0.9575 | 0.4965 | 150.29 |
| TabPFN-4 API | 5,000,000 | 0.9605 | 0.5055 | 1070.37 |
| LightGBM | 100,000 | 0.9219 | 0.2865 | 2.84 |
| LightGBM | 500,000 | 0.9412 | 0.3684 | 4.36 |
| LightGBM | 1,000,000 | 0.9422 | 0.3768 | 6.73 |
| LightGBM | 5,000,000 | 0.9504 | 0.3504 | 24.95 |
| XGBoost | 100,000 | 0.9161 | 0.1199 | 3.92 |
| XGBoost | 500,000 | 0.9394 | 0.2839 | 17.14 |
| XGBoost | 1,000,000 | 0.9438 | 0.3400 | 27.32 |
| XGBoost | 5,000,000 | 0.9525 | 0.3662 | 91.88 |

At 5 million training rows, TabPFN-4 achieved ROC-AUC 0.9605 and average precision 0.5055, compared with 0.9504 / 0.3504 for LightGBM and 0.9525 / 0.3662 for XGBoost. Its end-to-end time was about 17.8 minutes, compared with about 24.9 seconds for LightGBM and 91.9 seconds for XGBoost in this run. The hosted API prediction step accounted for most of TabPFN-4’s elapsed time. These results describe this sampled chronological holdout and these model settings; they do not show that the same ranking will hold on every time period or tuning setup.

The 100K, 500K, 1M, and 5M sizes have completed results in the log. No completed 10M result is currently recorded.

## What the notebook records and plots

I logged ROC-AUC, average precision, validation prevalence, fit time, prediction time, total runtime, training size, random seed, split cutoff, and peak local process RAM. The notebook plots the selected chronological split, model scores by training size, runtime, and local memory. The PR-AUC chart includes validation prevalence as a reference because app-download attributions are rare. Rerunning the plotting section reads the latest results CSV and refreshes the comparisons.

## Reproducing my work

1. Accept Kaggle’s competition terms and place `TalkingData-train.csv` under `dataset/`. The unlabeled supplement is optional.
2. Install dependencies with `uv sync` and open `day-1/main.ipynb` using the project environment.
3. Run the setup, schema, sampled audit, sample preparation, and validation cells in order. The selected samples are cached under the ignored `work/day-1/cache/` folder.
4. Use the local run-size settings to choose LightGBM and XGBoost experiments. Results append to `results/day-1/experiment_results.csv`.
5. TabPFN-4 uses the hosted API and requires `TABPFN_TOKEN` in the ignored `.env` file. The API section shows the account usage summary and estimated cost before a run. Choose sizes in `API_TRAIN_SIZES_TO_RUN`; set `RUN_TABPFN_API = False` to skip API submissions. Successful runs append to the same results log.

Kaggle data and API credentials are excluded from version control. I follow the competition terms and do not redistribute the downloaded files.

## Files produced

- `day-1/main.ipynb` — annotated research notebook, code explanations, and plots.
- `results/day-1/experiment_results.csv` — one row per completed or quota-limited experiment.
- `results/day-1/chronological_split.png` — selected train/validation timeline.
- `results/day-1/quality_by_training_size.png` — ROC-AUC and average precision comparisons.
- `results/day-1/runtime_and_memory_by_training_size.png` — runtime and local peak RAM comparisons.
- `work/day-1/cache/` — ignored local Parquet samples used to avoid rereading selected CSV blocks.
