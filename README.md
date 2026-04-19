# Wine quality — preprocessing & feature engineering (L4)

**Repository:** [https://github.com/ahmedali05252001/wine-quality-preprocessing](https://github.com/ahmedali05252001/wine-quality-preprocessing)

Ky repo përmban një **Jupyter notebook** që demonstron, hap pas hapi, **preprocessing** dhe **feature engineering** për të dhëna tabelare (**Wine Quality**, UCI), **para** trajnim të modeleve ML. Fokusi është metodologjia: cilësi e të dhënave, parandalim i *data leakage*, dhe matrica përfundimtare për modelim.

This repository is a **course-style L4 hands-on**: a reproducible **tabular preprocessing + feature engineering** pipeline on the UCI **Wine Quality** dataset (red + white combined). It is **not** a full modeling benchmark; the output is a clean **train/test feature matrix** with documented transformations.

---

## Dataset (what we use)

- **Source:** UCI Machine Learning Repository — *Wine Quality* (P. Cortez et al.). Dataset page: [Wine Quality (UCI)](https://archive.ics.uci.edu/dataset/186/wine+quality).
- **Files loaded in the notebook (HTTPS):**
  - `winequality-red.csv`
  - `winequality-white.csv`
- **Separator:** `;` (semicolon).
- **Rows (typical):** red ≈ 1 599 + white ≈ 4 898 → combined ≈ 6 497 before duplicate removal (exact counts appear in the notebook after `concat`).
- **Target column:** `quality` (integer score, commonly treated as **ordinal** / regression / multiclass depending on the course; here it is kept as **integer labels** for stratified splitting and for `SelectKBest` supervision).
- **Physicochemical inputs (both colors):** `fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`.
- **Added column:** `wine_type` ∈ {`red`, `white`} before modeling splits.

If UCI is blocked on your network, download the two CSVs manually, place them under `data/`, and adjust the first load cell in the notebook to read local paths (see comments there).

---

## Tools & stack (what we actually import)

Pinned in `requirements.txt` (install with `pip install -r requirements.txt`):

| Package | Version (pinned) | Role in this project |
|---------|------------------|----------------------|
| **Python** | 3.10+ recommended | runtime |
| **pandas** | 2.2.3 | I/O, tables, `qcut`/`cut`, `get_dummies`, duplicate checks |
| **numpy** | 2.1.3 | numeric arrays / dtypes |
| **scikit-learn** | 1.5.2 | `train_test_split`, `StandardScaler`, `OneHotEncoder`, `SelectKBest` + `f_classif` |
| **matplotlib** | 3.9.2 | plots |
| **seaborn** | 0.13.2 | heatmaps |
| **ipykernel** / **notebook** | 6.29.5 / 7.2.2 | run the `.ipynb` in Jupyter / VS Code |

No XGBoost / deep learning / SQL — intentionally minimal for a **preprocessing** lab.

---

## What the notebook does (pipeline order)

File: `notebooks/wine_quality_preprocessing.ipynb`. Order matters for **grading and leakage control**.

1. **Load & merge** red + white; add `wine_type`.
2. **Basic profiling:** `shape`, `dtypes`, `describe`.
3. **EDA heatmap (full sample):** Pearson correlation on numeric columns — **visualization only**; not used to fit preprocessing statistics.
4. **Missing values:** counts per column (UCI files are usually complete; imputation policy is “fit on train only” if ever needed).
5. **Duplicates:** `duplicated()`; rows removed from the combined table before splitting.
6. **Train / test split:** 80/20, `random_state=42`, **`stratify=quality`** when each class has enough samples (true for the combined dataset).
7. **Outliers:** **winsorization** to train-derived Tukey bounds \([Q_1 - 1.5\cdot IQR, Q_3 + 1.5\cdot IQR]\) per numeric physicochemical column; same bounds applied to test (no refitting on test).
8. **Feature engineering (train-aware):**
   - Derived columns, e.g. `total_acidity`, `free_so2_ratio`, `sugar_alcohol_ratio`.
   - **Binning:** `alcohol` → tertiles via `pd.qcut` **on train**; `pd.cut` on train+test with **train-derived** bin edges; then **one-hot** for bin columns with column alignment between train/test.
9. **Encoding:** `OneHotEncoder` for `wine_type`, **fit on train**, `handle_unknown="ignore"` for safety.
10. **Scaling:** `StandardScaler` **fit on train**, transform train + test.
11. **Feature selection:** `SelectKBest` with `f_classif`, **fit on train** only; reduces width of the modeling matrix.
12. **Correlation heatmap:** on the **selected, scaled train** features (post-selection view).

**Out of scope in this repo:** hyperparameter tuning, cross-validation training, or exporting a final production model. Those are natural **next** steps after this notebook.

---

## Repository layout

```
notebooks/wine_quality_preprocessing.ipynb   # main deliverable
requirements.txt                             # dependency pins
.gitignore                                   # venv, checkpoints, optional local CSVs under data/
tools/build_notebook.py                      # regenerates the notebook JSON from this script (optional)
```

---

## How to run locally

```bash
cd L4_wine_quality_preprocessing   # or rename the folder; content is the same
python -m venv .venv
.\.venv\Scripts\activate             # Windows PowerShell
python -m pip install -r requirements.txt
```

Then open `notebooks/wine_quality_preprocessing.ipynb` and run **Run All**.

---

## Methodology notes (for reports / grading)

- **Leakage:** any statistic that depends on the distribution of inputs (and especially the target for `SelectKBest`) is **fit on the training split only**; the test split is only **transformed**.
- **Outliers:** winsorization **preserves sample size** (unlike dropping rows) but changes extremes; mention this choice in your write-up.
- **Citation:** cite the UCI dataset and original paper in your course report, not only this README.

---

## License

Code and notebook: **educational / coursework**. The underlying wine data belong to their respective authors and UCI terms — cite appropriately.
