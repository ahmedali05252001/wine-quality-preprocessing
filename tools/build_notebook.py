"""One-off script to emit notebooks/wine_quality_preprocessing.ipynb (no nbformat dependency)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "wine_quality_preprocessing.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]}


def code(text: str) -> dict:
    lines = text.split("\n")
    src = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


cells = [
    md(
        "# L4 — Wine quality: preprocessing & feature engineering\n\n"
        "**Dataset:** UCI *Wine Quality* (red + white), combined with `wine_type`.\n\n"
        "**Goal:** reproducible **train-safe** preprocessing (no leakage from test into fitted stats) "
        "plus simple **feature engineering** and a **correlation heatmap** on the modeling matrix.\n"
    ),
    code(
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "from sklearn.feature_selection import SelectKBest, f_classif\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n\n"
        "sns.set_theme(style=\"whitegrid\", context=\"talk\")\n"
        "plt.rcParams[\"figure.figsize\"] = (10, 6)\n\n"
        "DATA_DIR = Path(\"data\")\n"
        "DATA_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "UCI_RED = (\n"
        "    \"https://archive.ics.uci.edu/ml/machine-learning-databases/\"\n"
        "    \"wine-quality/winequality-red.csv\"\n"
        ")\n"
        "UCI_WHITE = (\n"
        "    \"https://archive.ics.uci.edu/ml/machine-learning-databases/\"\n"
        "    \"wine-quality/winequality-white.csv\"\n"
        ")\n\n"
        "def load_wine_csv(url: str, wine_type: str) -> pd.DataFrame:\n"
        "    try:\n"
        "        df = pd.read_csv(url, sep=\";\")\n"
        "    except Exception as e:\n"
        "        fname = DATA_DIR / (\"winequality-red.csv\" if wine_type == \"red\" else \"winequality-white.csv\")\n"
        "        raise RuntimeError(\n"
        "            f\"Download failed ({e}). Save UCI CSV as: {fname} \"\n"
        "            \"and rerun with local read in the next cell if needed.\"\n"
        "        ) from e\n"
        "    df[\"wine_type\"] = wine_type\n"
        "    return df\n\n"
        "red = load_wine_csv(UCI_RED, \"red\")\n"
        "white = load_wine_csv(UCI_WHITE, \"white\")\n"
        "df = pd.concat([red, white], ignore_index=True)\n"
        "df.head()"
    ),
    md("## 1) Dataset provenance + basic info"),
    code(
        "print(\"Shape:\", df.shape)\n"
        "print(\"Columns:\", list(df.columns))\n"
        "print(\"\\nDtypes:\")\n"
        "print(df.dtypes)\n"
        "df.describe().T"
    ),
    md(
        "## 1b) Exploratory correlation heatmap (raw numeric columns)\n\n"
        "This uses the **full** table (before train/test split) only for **EDA visualization**. "
        "Modeling decisions below still follow **train-only fitting** rules."
    ),
    code(
        "num_cols = df.select_dtypes(include=[np.number]).columns.tolist()\n"
        "c_raw = df[num_cols].corr(method=\"pearson\")\n"
        "fig, ax = plt.subplots(figsize=(12, 10))\n"
        "sns.heatmap(c_raw, annot=False, cmap=\"vlag\", center=0, ax=ax)\n"
        "ax.set_title(\"Raw Pearson correlation (EDA on full sample)\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md("## 2) Preprocessing — missing values"),
    code(
        "missing = df.isna().sum().sort_values(ascending=False)\n"
        "print(\"Missing per column:\")\n"
        "display(missing[missing > 0] if missing.max() > 0 else missing)\n"
        "print(\"Total missing cells:\", int(missing.sum()))"
    ),
    md(
        "**Imputation policy (if needed):** fit statistics on **train only** after split. "
        "UCI wine files are usually complete; this cell is mainly to show the check."
    ),
    md("## 3) Preprocessing — duplicate rows"),
    code(
        "dup_mask = df.duplicated()\n"
        "n_dup = int(dup_mask.sum())\n"
        "print(\"Duplicate rows:\", n_dup)\n"
        "df = df.loc[~dup_mask].reset_index(drop=True)\n"
        "print(\"Shape after dropping duplicates:\", df.shape)"
    ),
    md("## 4) Define target + features; stratified train/test split"),
    code(
        "TARGET = \"quality\"\n"
        "y = df[TARGET].astype(int)\n"
        "X_raw = df.drop(columns=[TARGET])\n\n"
        "counts = y.value_counts()\n"
        "strat = y if counts.min() >= 2 else None\n"
        "X_train_raw, X_test_raw, y_train, y_test = train_test_split(\n"
        "    X_raw,\n"
        "    y,\n"
        "    test_size=0.2,\n"
        "    random_state=42,\n"
        "    stratify=strat,\n"
        ")\n"
        "print(\"Train:\", X_train_raw.shape, \"Test:\", X_test_raw.shape)\n"
        "print(\"Train quality counts:\\n\", y_train.value_counts().sort_index())"
    ),
    md(
        "## 5) Preprocessing — outliers (winsorize using **train IQR**)\n\n"
        "We clip extreme values to **[Q1 - 1.5·IQR, Q3 + 1.5·IQR]** per numeric column, "
        "with bounds learned from **train** only, then applied to train and test."
    ),
    code(
        "CAT_COLS = [\"wine_type\"]\n"
        "NUM_COLS = [c for c in X_train_raw.columns if c not in CAT_COLS]\n\n\n"
        "def winsorize_from_train(train: pd.DataFrame, apply: pd.DataFrame, cols: list[str], k: float = 1.5):\n"
        "    bounds: dict[str, tuple[float, float]] = {}\n"
        "    out = apply.copy()\n"
        "    for c in cols:\n"
        "        q1, q3 = train[c].quantile([0.25, 0.75])\n"
        "        iqr = q3 - q1\n"
        "        lo, hi = q1 - k * iqr, q3 + k * iqr\n"
        "        bounds[c] = (float(lo), float(hi))\n"
        "        out[c] = out[c].clip(lo, hi)\n"
        "    return out, bounds\n\n\n"
        "X_train_w, bounds = winsorize_from_train(X_train_raw, X_train_raw, NUM_COLS)\n"
        "X_test_w, _ = winsorize_from_train(X_train_raw, X_test_raw, NUM_COLS)\n"
        "pd.DataFrame.from_dict(bounds, orient=\"index\", columns=[\"lo\", \"hi\"]).head(8)"
    ),
    md("## 6) Feature engineering — new columns + binning (train-safe)"),
    code(
        "def add_engineered_features(x: pd.DataFrame, train_ref: pd.DataFrame) -> pd.DataFrame:\n"
        "    out = x.copy()\n"
        "    out[\"total_acidity\"] = out[\"fixed acidity\"] + out[\"volatile acidity\"]\n"
        "    out[\"free_so2_ratio\"] = out[\"free sulfur dioxide\"] / (out[\"total sulfur dioxide\"] + 1e-6)\n"
        "    out[\"sugar_alcohol_ratio\"] = out[\"residual sugar\"] / (out[\"alcohol\"] + 1e-6)\n"
        "    _, bin_edges = pd.qcut(train_ref[\"alcohol\"], q=3, retbins=True, duplicates=\"drop\")\n"
        "    out[\"alcohol_bin\"] = pd.cut(out[\"alcohol\"], bins=bin_edges, include_lowest=True)\n"
        "    return out\n\n\n"
        "X_train_fe = add_engineered_features(X_train_w, X_train_w)\n"
        "X_test_fe = add_engineered_features(X_test_w, X_train_w)\n\n"
        "ohe_cols = [\"alcohol_bin\"]\n"
        "X_train_fe = pd.get_dummies(X_train_fe, columns=ohe_cols, drop_first=False, dtype=float)\n"
        "X_test_fe = pd.get_dummies(X_test_fe, columns=ohe_cols, drop_first=False, dtype=float)\n"
        "X_test_fe = X_test_fe.reindex(columns=X_train_fe.columns, fill_value=0.0)\n"
        "X_train_fe.head()"
    ),
    md("## 7) Encoding categorical `wine_type` (OneHot, **fit on train** only)"),
    code(
        "ohe = OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False)\n"
        "wt_train = ohe.fit_transform(X_train_fe[[\"wine_type\"]])\n"
        "wt_test = ohe.transform(X_test_fe[[\"wine_type\"]])\n"
        "wt_cols = list(ohe.get_feature_names_out([\"wine_type\"]))\n"
        "X_train_enc = X_train_fe.drop(columns=[\"wine_type\"]).reset_index(drop=True)\n"
        "X_test_enc = X_test_fe.drop(columns=[\"wine_type\"]).reset_index(drop=True)\n"
        "X_train_enc = pd.concat([X_train_enc, pd.DataFrame(wt_train, columns=wt_cols)], axis=1)\n"
        "X_test_enc = pd.concat([X_test_enc, pd.DataFrame(wt_test, columns=wt_cols)], axis=1)\n"
        "X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)\n"
        "X_train_enc.shape, X_test_enc.shape"
    ),
    md("## 8) Feature scaling — `StandardScaler` (**fit on train**)"),
    code(
        "scaler = StandardScaler()\n"
        "X_train_scaled = scaler.fit_transform(X_train_enc)\n"
        "X_test_scaled = scaler.transform(X_test_enc)\n"
        "X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train_enc.columns)\n"
        "X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_train_enc.columns)\n"
        "X_train_scaled.describe().T[[\"mean\", \"std\"]].head()"
    ),
    md("## 9) Feature selection — `SelectKBest` (ANOVA F), **fit on train**"),
    code(
        "K = min(12, X_train_scaled.shape[1])\n"
        "selector = SelectKBest(score_func=f_classif, k=K)\n"
        "X_train_sel = selector.fit_transform(X_train_scaled, y_train)\n"
        "X_test_sel = selector.transform(X_test_scaled)\n"
        "support = selector.get_support()\n"
        "selected = X_train_scaled.columns[support].tolist()\n"
        "print(\"Selected features (k=%d):\" % K)\n"
        "print(selected)\n"
        "scores = pd.Series(selector.scores_, index=X_train_scaled.columns).sort_values(ascending=False)\n"
        "scores.head(15)"
    ),
    md("## 10) Correlation heatmap — selected train features"),
    code(
        "X_sel_df = pd.DataFrame(X_train_sel, columns=selected)\n"
        "corr = X_sel_df.corr(method=\"pearson\")\n"
        "fig, ax = plt.subplots(figsize=(11, 9))\n"
        "sns.heatmap(corr, annot=False, cmap=\"vlag\", center=0, ax=ax)\n"
        "ax.set_title(\"Correlation heatmap — selected + scaled train features\")\n"
        "plt.tight_layout()\n"
        "plt.show()\n"
        "corr.round(2)"
    ),
    md(
        "## 11) Wrap-up\n\n"
        "You now have **train/test matrices** with: duplicates removed, optional missing checks, "
        "**winsorized** numeric extremes (train bounds), **engineered** columns, **one-hot** wine type, "
        "**standardized** features, and **SelectKBest** feature selection — all with **fit on train** rules.\n\n"
        "**Next (optional L5+):** train a regressor/classifier for `quality` and tune hyperparameters using CV.\n"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote", OUT)
