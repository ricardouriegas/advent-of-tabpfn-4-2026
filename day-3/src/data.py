"""Data loading, leakage-free splitting, and regime generators for Triagegeist."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

LEAKAGE_COLS = ["disposition", "ed_los_hours"]
ID_COLS = ["patient_id"]
TARGET_COL = "triage_acuity"
TEXT_COL = "chief_complaint_raw"

VITAL_COLS = [
    "systolic_bp",
    "diastolic_bp",
    "mean_arterial_pressure",
    "pulse_pressure",
    "heart_rate",
    "respiratory_rate",
    "temperature_c",
    "spo2",
    "gcs_total",
    "pain_score",
    "shock_index",
    "news2_score",
]


def load_merged_triagegeist(
    dataset_dir: str | Path = "dataset/triagegeist",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load train.csv joined with chief_complaints.csv and patient_history.csv."""
    d = Path(dataset_dir)
    train_df = pd.read_csv(d / "train.csv")
    cc_df = pd.read_csv(d / "chief_complaints.csv")[["patient_id", TEXT_COL]]
    hx_df = pd.read_csv(d / "patient_history.csv")

    merged = train_df.merge(cc_df, on="patient_id", how="left").merge(
        hx_df, on="patient_id", how="left"
    )
    y = merged[TARGET_COL].astype(int).copy()
    drop_cols = [c for c in [*ID_COLS, *LEAKAGE_COLS, TARGET_COL] if c in merged.columns]
    X = merged.drop(columns=drop_cols)
    return X, y


def get_or_create_splits(
    dataset_dir: str | Path = "dataset/triagegeist",
    work_dir: str | Path = "work/day-3",
    val_size: int = 2000,
    test_size: int = 10000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Return cached stratified (X_train_pool, y_train_pool, X_val, y_val, X_test, y_test)."""
    w = Path(work_dir)
    w.mkdir(parents=True, exist_ok=True)
    paths = {
        k: w / f"{k}.parquet"
        for k in ["train_pool", "val", "test"]
    }
    if all(p.exists() for p in paths.values()):
        tr = pd.read_parquet(paths["train_pool"])
        va = pd.read_parquet(paths["val"])
        te = pd.read_parquet(paths["test"])
        return (
            tr.drop(columns=[TARGET_COL]),
            tr[TARGET_COL].astype(int),
            va.drop(columns=[TARGET_COL]),
            va[TARGET_COL].astype(int),
            te.drop(columns=[TARGET_COL]),
            te[TARGET_COL].astype(int),
        )

    X, y = load_merged_triagegeist(dataset_dir)
    X_rem, X_test, y_rem, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_pool, X_val, y_pool, y_val = train_test_split(
        X_rem, y_rem, test_size=val_size, stratify=y_rem, random_state=random_state
    )

    for name, Xp, yp in [
        ("train_pool", X_pool, y_pool),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        out = Xp.copy()
        out[TARGET_COL] = yp.values
        out.reset_index(drop=True).to_parquet(paths[name], index=False)

    return (
        X_pool.reset_index(drop=True),
        y_pool.reset_index(drop=True),
        X_val.reset_index(drop=True),
        y_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    n_samples: int,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return a stratified subsample of size n_samples."""
    if n_samples >= len(X):
        return X.copy(), y.copy()
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=n_samples, stratify=y, random_state=random_state
    )
    return X_sub.reset_index(drop=True), y_sub.reset_index(drop=True)


def prepare_gbdt_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    tfidf_components: int = 16,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categoricals and TF-IDF SVD text features for LightGBM / XGBoost."""
    Xtr = X_train.copy()
    Xva = X_val.copy()

    if TEXT_COL in Xtr.columns:
        vec = TfidfVectorizer(max_features=1500, ngram_range=(1, 2), min_df=2)
        tr_tfidf = vec.fit_transform(Xtr[TEXT_COL].fillna("").astype(str))
        va_tfidf = vec.transform(Xva[TEXT_COL].fillna("").astype(str))
        n_comp = min(tfidf_components, max(2, tr_tfidf.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
        tr_svd = svd.fit_transform(tr_tfidf)
        va_svd = svd.transform(va_tfidf)
        for i in range(n_comp):
            Xtr[f"cc_svd_{i}"] = tr_svd[:, i]
            Xva[f"cc_svd_{i}"] = va_svd[:, i]
        Xtr = Xtr.drop(columns=[TEXT_COL])
        Xva = Xva.drop(columns=[TEXT_COL])

    cat_cols = list(Xtr.select_dtypes(include=["object", "category"]).columns)
    if cat_cols:
        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2
        )
        Xtr[cat_cols] = enc.fit_transform(Xtr[cat_cols].astype(str))
        Xva[cat_cols] = enc.transform(Xva[cat_cols].astype(str))

    return Xtr, Xva


def make_noisy_features_regime(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    noise_std_mult: float = 0.75,
    missing_rate: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject realistic sensor Gaussian noise and missingness into vital signs."""
    rng = np.random.default_rng(random_state)
    Xtr = X_train.copy()
    Xva = X_val.copy()
    cols = [c for c in VITAL_COLS if c in Xtr.columns]
    for col in cols:
        std = float(Xtr[col].std(skipna=True) or 1.0)
        for df in (Xtr, Xva):
            vals = df[col].to_numpy(dtype=float, copy=True)
            vals += rng.normal(0.0, noise_std_mult * std, size=len(vals))
            mask = rng.random(len(vals)) < missing_rate
            vals[mask] = np.nan
            df[col] = vals
    return Xtr, Xva


def make_label_noise_regime(
    y_train: pd.Series,
    flip_rate: float = 0.20,
    random_state: int = 42,
) -> pd.Series:
    """Flip a fraction of training ESI labels to an adjacent acuity level."""
    rng = np.random.default_rng(random_state)
    y_noisy = y_train.to_numpy(dtype=int, copy=True)
    flip_mask = rng.random(len(y_noisy)) < flip_rate
    for idx in np.where(flip_mask)[0]:
        cur = y_noisy[idx]
        if cur == 1:
            y_noisy[idx] = 2
        elif cur == 5:
            y_noisy[idx] = 4
        else:
            y_noisy[idx] = cur + int(rng.choice([-1, 1]))
    return pd.Series(y_noisy, index=y_train.index, name=y_train.name)


def make_high_dim_regime(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    n_tfidf: int = 100,
    n_distractors: int = 80,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expand feature space with dense TF-IDF text dimensions and noisy distractors."""
    rng = np.random.default_rng(random_state)
    Xtr = X_train.copy()
    Xva = X_val.copy()

    if TEXT_COL in Xtr.columns:
        vec = TfidfVectorizer(max_features=n_tfidf, ngram_range=(1, 2), min_df=2)
        tr_dense = vec.fit_transform(Xtr[TEXT_COL].fillna("").astype(str)).toarray()
        va_dense = vec.transform(Xva[TEXT_COL].fillna("").astype(str)).toarray()
        tfidf_cols = [f"tfidf_{i}" for i in range(tr_dense.shape[1])]
        Xtr = pd.concat([Xtr, pd.DataFrame(tr_dense, columns=tfidf_cols, index=Xtr.index)], axis=1)
        Xva = pd.concat([Xva, pd.DataFrame(va_dense, columns=tfidf_cols, index=Xva.index)], axis=1)

    tr_noise = rng.normal(0.0, 1.0, size=(len(Xtr), n_distractors))
    va_noise = rng.normal(0.0, 1.0, size=(len(Xva), n_distractors))
    noise_cols = [f"distractor_{i}" for i in range(n_distractors)]
    Xtr = pd.concat([Xtr, pd.DataFrame(tr_noise, columns=noise_cols, index=Xtr.index)], axis=1)
    Xva = pd.concat([Xva, pd.DataFrame(va_noise, columns=noise_cols, index=Xva.index)], axis=1)
    return Xtr, Xva


def make_imbalanced_regime(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    esi1_keep_frac: float = 0.15,
    esi2_keep_frac: float = 0.40,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Subsample ESI-1 and ESI-2 to simulate extreme critical-case rarity."""
    rng = np.random.default_rng(random_state)
    keep_idx = []
    for cls, frac in [(1, esi1_keep_frac), (2, esi2_keep_frac), (3, 1.0), (4, 1.0), (5, 1.0)]:
        cls_idx = np.where(y_train.to_numpy() == cls)[0]
        if frac < 1.0:
            n_keep = max(10, int(len(cls_idx) * frac))
            cls_idx = rng.choice(cls_idx, size=n_keep, replace=False)
        keep_idx.append(cls_idx)
    idx = np.sort(np.concatenate(keep_idx))
    return X_train.iloc[idx].reset_index(drop=True), y_train.iloc[idx].reset_index(drop=True)
