# Advent of TabPFN-4: TalkingData at Scale

The Day 1 research walkthrough lives in [`day-1/main.ipynb`](day-1/main.ipynb). It compares hosted TabPFN-4 with local LightGBM and XGBoost on Kaggle's TalkingData click-attribution data.

## Get started

1. Accept the competition rules and download the data from the [Kaggle competition page](https://www.kaggle.com/competitions/talkingdata-adtracking-fraud-detection/data).
2. Put `TalkingData-train.csv` and, if available, `TalkingData-test_supplement.csv` in `dataset/`. The notebook uses the labeled training file for its time-based validation; the unlabeled supplement is not an evaluation set.
3. On macOS, install the LightGBM OpenMP runtime with `brew install libomp`. Install Python 3.13 and [uv](https://docs.astral.sh/uv/), then run `uv sync` and `uv run python -m ipykernel install --user --name talkingdata-day1 --display-name "Python 3.13 (TalkingData Day 1)"`.
4. Open `day-1/main.ipynb` with that kernel. Copy `.env.example` to `.env` and set `TABPFN_TOKEN` only if you later choose to run the hosted model.

The Kaggle files and API token are excluded from Git. The notebook explains the target definition, bounded sampling, chronological validation, metrics, code, and plots. The TabPFN-4 section displays the account usage summary and estimates selected run costs before submitting. Set `RUN_TABPFN_API = False` to skip API requests, or set it to `True` to submit the sizes in `API_TRAIN_SIZES_TO_RUN`; check the current quota and estimates before enabling it.
