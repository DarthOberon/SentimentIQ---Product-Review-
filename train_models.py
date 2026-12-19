"""
SentimentIQ – Model Training & Comparison
==========================================
Inputs : dataset/features/summary/   (X_train/test.npz, y_train/test.npy, *.pkl)
         dataset/features/combined/  (same layout)
Outputs: dataset/models/<variant>/<model_key>.pkl
         dataset/models/training_report.txt

Models compared (per variant)
------------------------------
  mnb       – MultinomialNB (default alpha=1.0)
  lr        – LogisticRegression (default, no class weight)
  lr_bal    – LogisticRegression (class_weight="balanced")

What is NOT done here
---------------------
- No tuning using test-set results.
- Rate, product_name or any metadata column is never used.
- No existing files are modified.
- Evaluation is strictly on the held-out test split prepared in
  prepare_features.py.
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).parent
FEAT_DIR   = ROOT / "dataset" / "features"
MODELS_DIR = ROOT / "dataset" / "models"
REPORT_FILE = MODELS_DIR / "training_report.txt"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Variants to process (review is intentionally excluded: vocab size is only
# 333 features and the text is too short for meaningful classification)
VARIANTS = ["summary", "combined"]

# Model definitions  ─────────────────────────────────────────────────────────
# Each entry: (key, display_name, sklearn_estimator)
# Default hyperparameters only; no tuning is performed here.
MODEL_DEFS = [
    (
        "mnb",
        "MultinomialNB (default)",
        MultinomialNB(),
    ),
    (
        "lr",
        "LogisticRegression (default)",
        LogisticRegression(max_iter=1000, random_state=42),
    ),
    (
        "lr_bal",
        "LogisticRegression (class_weight=balanced)",
        LogisticRegression(max_iter=1000, random_state=42,
                           class_weight="balanced"),
    ),
]

# ---------------------------------------------------------------------------
# Report buffer
# ---------------------------------------------------------------------------
_lines: list[str] = []

def rlog(*args: str) -> None:
    line = " ".join(str(a) for a in args)
    _lines.append(line)
    print(line)

def rlog_sep(char: str = "-", width: int = 72) -> None:
    rlog(char * width)

def rlog_section(title: str) -> None:
    rlog("")
    rlog_sep("=")
    rlog(f"  {title}")
    rlog_sep("=")

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
_checks: list[tuple[str, bool, str]] = []

def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {label}"
    if detail:
        msg += f"  — {detail}"
    rlog(msg)
    _checks.append((label, condition, detail))


# ---------------------------------------------------------------------------
# Pretty confusion matrix
# ---------------------------------------------------------------------------
def fmt_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> str:
    """Return a neatly padded confusion matrix string."""
    w = max(len(n) for n in class_names) + 2
    header = " " * (w + 2) + "  ".join(f"{n:>{w}}" for n in class_names)
    rows   = [header, "-" * len(header)]
    for i, row_name in enumerate(class_names):
        vals = "  ".join(f"{cm[i, j]:>{w},}" for j in range(len(class_names)))
        rows.append(f"{row_name:>{w}}  {vals}")
    return "\n".join(rows)


# ===========================================================================
# 0. Script overview
# ===========================================================================
rlog_section("0. OVERVIEW")
rlog("Variants : " + ", ".join(VARIANTS))
rlog("Models   : " + "  |  ".join(f"{k} = {n}" for k, n, _ in MODEL_DEFS))
rlog("")
rlog("Training protocol:")
rlog("  - Fit on X_train / y_train only.")
rlog("  - Evaluate on X_test / y_test (held-out, never seen during fit).")
rlog("  - No hyperparameter tuning is performed.")
rlog("  - 'balanced' variant re-weights the loss to compensate for the")
rlog("    dominant positive class (~79%) suppressing neutral (~5%).")

# ===========================================================================
# Main loop
# ===========================================================================

# Collect summary rows for the final comparison table
comparison_rows: list[dict] = []

for variant in VARIANTS:

    rlog_section(f"VARIANT: {variant.upper()}")

    var_feat_dir   = FEAT_DIR  / variant
    var_models_dir = MODELS_DIR / variant
    var_models_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # S1  Load artefacts
    # -----------------------------------------------------------------------
    rlog("--- S1. Load saved artefacts ---")

    X_train = sp.load_npz(str(var_feat_dir / "X_train.npz"))
    X_test  = sp.load_npz(str(var_feat_dir / "X_test.npz"))
    y_train = np.load(var_feat_dir / "y_train.npy")
    y_test  = np.load(var_feat_dir / "y_test.npy")

    with open(var_feat_dir / "label_encoder.pkl", "rb") as fh:
        le = pickle.load(fh)
    with open(var_feat_dir / "tfidf_vectorizer.pkl", "rb") as fh:
        vec = pickle.load(fh)

    class_names = list(le.classes_)   # ['negative', 'neutral', 'positive']

    rlog(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
    rlog(f"  X_test  : {X_test.shape}    y_test  : {y_test.shape}")
    rlog(f"  Classes : {class_names}  (encoder: {dict(zip(le.classes_, le.transform(le.classes_)))})")
    rlog(f"  Vocabulary size: {len(vec.vocabulary_):,}")

    # -----------------------------------------------------------------------
    # S2  Data-alignment validation
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S2. Data-alignment validation ---")

    check(f"[{variant}] X_train rows == y_train length",
          X_train.shape[0] == len(y_train),
          f"{X_train.shape[0]} vs {len(y_train)}")
    check(f"[{variant}] X_test rows == y_test length",
          X_test.shape[0] == len(y_test),
          f"{X_test.shape[0]} vs {len(y_test)}")
    check(f"[{variant}] X_train and X_test same feature count",
          X_train.shape[1] == X_test.shape[1],
          f"{X_train.shape[1]} vs {X_test.shape[1]}")
    check(f"[{variant}] Label values within encoder range",
          set(np.unique(np.concatenate([y_train, y_test]))).issubset(
              set(le.transform(le.classes_))),
          "")

    rlog(f"  Train class distribution:")
    for cls, enc in zip(le.classes_, le.transform(le.classes_)):
        n = (y_train == enc).sum()
        rlog(f"    {cls:<10} ({enc}) : {n:,}  ({n/len(y_train)*100:.1f}%)")
    rlog(f"  Test class distribution:")
    for cls, enc in zip(le.classes_, le.transform(le.classes_)):
        n = (y_test == enc).sum()
        rlog(f"    {cls:<10} ({enc}) : {n:,}  ({n/len(y_test)*100:.1f}%)")

    # -----------------------------------------------------------------------
    # S3  Train, evaluate, and save each model
    # -----------------------------------------------------------------------
    for model_key, model_name, estimator in MODEL_DEFS:

        rlog("")
        rlog_sep("-")
        rlog(f"  Model: {model_name}")
        rlog_sep("-")

        # -- Train --
        rlog("  Fitting on training data ...")
        estimator.fit(X_train, y_train)
        rlog("  Done.")

        # -- Predict --
        y_pred = estimator.predict(X_test)

        # -- Metrics --
        acc      = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro",
                            zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted",
                               zero_division=0)
        cm = confusion_matrix(y_test, y_pred,
                              labels=le.transform(le.classes_))
        cls_report = classification_report(
            y_test, y_pred,
            target_names=class_names,
            zero_division=0,
        )

        rlog(f"  Accuracy        : {acc:.4f}  ({acc*100:.2f}%)")
        rlog(f"  Macro F1        : {macro_f1:.4f}")
        rlog(f"  Weighted F1     : {weighted_f1:.4f}")
        rlog("")
        rlog("  Per-class report:")
        for line in cls_report.splitlines():
            rlog(f"    {line}")
        rlog("")
        rlog("  Confusion matrix (rows=actual, cols=predicted):")
        for cm_line in fmt_confusion_matrix(cm, class_names).splitlines():
            rlog(f"    {cm_line}")

        # -- Save model --
        model_path = var_models_dir / f"{model_key}.pkl"
        with open(model_path, "wb") as fh:
            pickle.dump(estimator, fh)
        rlog(f"  Saved -> {model_path.name}")

        # -- Reload validation --
        with open(model_path, "rb") as fh:
            reloaded = pickle.load(fh)
        y_pred_rt = reloaded.predict(X_test)
        check(f"[{variant}/{model_key}] Reloaded model predictions identical",
              np.array_equal(y_pred_rt, y_pred))

        # Collect for comparison table
        comparison_rows.append({
            "variant"    : variant,
            "model"      : model_key,
            "model_name" : model_name,
            "accuracy"   : acc,
            "macro_f1"   : macro_f1,
            "weighted_f1": weighted_f1,
        })


# ===========================================================================
# COMPARISON TABLE
# ===========================================================================
rlog_section("COMPARISON TABLE")

rlog(f"{'Variant':<10}  {'Model':<10}  {'Accuracy':>9}  "
     f"{'Macro F1':>9}  {'Weighted F1':>12}")
rlog_sep("-")
for row in comparison_rows:
    rlog(f"{row['variant']:<10}  {row['model']:<10}  "
         f"{row['accuracy']:>9.4f}  {row['macro_f1']:>9.4f}  "
         f"{row['weighted_f1']:>12.4f}")

rlog("")
rlog("How to read this table:")
rlog("  Accuracy     – overall fraction correct (misleading when classes are imbalanced).")
rlog("  Macro F1     – unweighted average F1 across all 3 classes; penalises")
rlog("                 poor performance on the minority neutral class (~5%).")
rlog("  Weighted F1  – F1 weighted by class support; dominated by the positive")
rlog("                 class (~79%) and tends to track accuracy closely.")
rlog("")
rlog("Stratification note:")
rlog("  'neutral' is 5% of the data.  A model predicting everything as 'positive'")
rlog("  would achieve ~80% accuracy but Macro F1 near 0.3.  Use Macro F1 as the")
rlog("  primary metric for comparing models in an imbalanced setting.")
rlog("")

# Highlight best macro F1 per variant
for variant in VARIANTS:
    subset = [r for r in comparison_rows if r["variant"] == variant]
    best   = max(subset, key=lambda r: r["macro_f1"])
    rlog(f"  Best Macro F1 for '{variant}': {best['model_name']}  "
         f"({best['macro_f1']:.4f})")


# ===========================================================================
# VALIDATION SUMMARY
# ===========================================================================
rlog_section("VALIDATION SUMMARY")

n_pass = sum(1 for _, ok, _ in _checks if ok)
n_fail = sum(1 for _, ok, _ in _checks if not ok)
rlog(f"Total checks : {len(_checks)}")
rlog(f"Passed       : {n_pass}")
rlog(f"Failed       : {n_fail}")
if n_fail:
    rlog("FAILED CHECKS:")
    for label, ok, detail in _checks:
        if not ok:
            rlog(f"  [FAIL] {label}  — {detail}")
else:
    rlog("ALL CHECKS PASSED.")


# ===========================================================================
# SAVE REPORT
# ===========================================================================
rlog_section("SAVE REPORT")

with open(REPORT_FILE, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_lines))

rlog(f"Report saved -> {REPORT_FILE}")
rlog("")

if n_fail:
    raise SystemExit(1)

rlog("Done.")
