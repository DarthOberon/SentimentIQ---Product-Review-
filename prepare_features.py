"""
SentimentIQ – Feature Preparation  (TF-IDF, train/test split)
==============================================================
Inputs : dataset/preprocessed/variant_review.csv
         dataset/preprocessed/variant_summary.csv
         dataset/preprocessed/variant_combined.csv
Outputs: dataset/features/<variant>/
           train_indices.npy
           test_indices.npy
           X_train.npz          (sparse TF-IDF matrix)
           X_test.npz           (sparse TF-IDF matrix)
           y_train.npy          (integer-encoded labels)
           y_test.npy           (integer-encoded labels)
           tfidf_vectorizer.pkl (fitted sklearn TfidfVectorizer)
           label_encoder.pkl    (fitted sklearn LabelEncoder)
         dataset/features/features_report.txt

Design decisions
----------------
- Split strategy: StratifiedGroupKFold(n_splits=5), using the exact
  tokenised text as the group key.  One fold is held out as the test
  set (80 / 20 split).  Grouping by text guarantees that identical
  texts cannot appear in both train and test.
- TF-IDF: fitted on training text ONLY; test text is transformed with
  the fitted vectoriser (no data leakage).
- Settings: max_features=20000, min_df=5, sublinear_tf=True,
  ngram_range=(1, 2).  Negation words preserved from nlp_preprocessing.
- Label encoding: Sentiment strings -> integers via LabelEncoder.
  Mapping is saved inside label_encoder.pkl.

What is NOT done here
---------------------
- No stopword removal, stemming, or lemmatisation.
- Rate, product_name, or any metadata column is NOT used as a feature.
- No model training, evaluation, or prediction.
- Existing files are never modified.
"""

import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)   # suppress sparse slice warnings

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).parent
PREP_DIR  = ROOT / "dataset" / "preprocessed"
FEAT_DIR  = ROOT / "dataset" / "features"
REPORT_FILE = FEAT_DIR / "features_report.txt"

FEAT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = {
    "review"  : PREP_DIR / "variant_review.csv",
    "summary" : PREP_DIR / "variant_summary.csv",
    "combined": PREP_DIR / "variant_combined.csv",
}

# Token column name per variant (must match nlp_preprocessing.py output)
TOKEN_COL = {
    "review"  : "tokens_review",
    "summary" : "tokens_summary",
    "combined": "tokens_combined",
}

# ---------------------------------------------------------------------------
# TF-IDF settings  (applied identically to all three variants)
# ---------------------------------------------------------------------------
TFIDF_PARAMS = dict(
    max_features = 20_000,   # vocabulary ceiling
    min_df       = 5,        # ignore terms appearing in <5 documents
    sublinear_tf = True,     # 1 + log(tf) instead of raw tf; reduces
                             # length bias between classes
    ngram_range  = (1, 2),   # unigrams + bigrams
    analyzer     = "word",
    strip_accents = None,    # text already cleaned; don't alter tokens
    lowercase     = False,   # already lower-cased; skip to avoid surprises
    token_pattern = r"(?u)\b\w[\w']*\b",   # keep apostrophes (don't, can't …)
)

SPLIT_RANDOM_STATE = 42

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


# ===========================================================================
# SECTION 0 – Overview
# ===========================================================================
rlog_section("0. OVERVIEW")

rlog("Variants processed : review, summary, combined")
rlog("TF-IDF settings:")
for k, v in TFIDF_PARAMS.items():
    rlog(f"  {k:<18} = {v}")
rlog("")
rlog("Split: StratifiedGroupKFold(n_splits=5), 1 fold as test set (~80/20).")
rlog("  Groups = exact tokenised text string.")
rlog("  Guarantee: identical texts appear in train OR test, never both.")
rlog("  Limitation: a group that spans all 3 sentiment classes cannot be")
rlog("  placed entirely in one fold without breaking stratification.")
rlog("  Such groups will be noted in the report.")

_all_checks: list[tuple[str, bool, str]] = []   # (label, passed, detail)

def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    msg = f"  [{status}] {label}"
    if detail:
        msg += f"  — {detail}"
    rlog(msg)
    _all_checks.append((label, condition, detail))


# ===========================================================================
# Process each variant
# ===========================================================================

for variant_name, csv_path in VARIANTS.items():

    rlog_section(f"VARIANT: {variant_name.upper()}")

    # -----------------------------------------------------------------------
    # S1  Load
    # -----------------------------------------------------------------------
    rlog("--- S1. Load ---")
    df = pd.read_csv(csv_path)
    tok_col = TOKEN_COL[variant_name]

    rlog(f"  Loaded {csv_path.name}  shape={df.shape}")
    rlog(f"  Columns: {list(df.columns)}")

    # -----------------------------------------------------------------------
    # S2  Inspect and exclude empty texts
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S2. Empty text inspection ---")

    empty_mask = df[tok_col].isna() | (df[tok_col].str.strip() == "")
    n_empty = empty_mask.sum()
    rlog(f"  Empty texts found: {n_empty:,}")

    if n_empty > 0:
        rlog("  Sentiment breakdown of empty rows:")
        rlog(df[empty_mask]["Sentiment"].value_counts().to_string())
        rlog("  Action: excluding empty rows from this variant.")
        df = df[~empty_mask].copy()
        rlog(f"  Rows after exclusion: {len(df):,}")
    else:
        rlog("  No empty texts — no rows excluded.")

    rlog(f"  Working row count: {len(df):,}")

    # -----------------------------------------------------------------------
    # S3  Duplicate-text / label-conflict audit
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S3. Duplicate text — sentiment label conflict audit ---")
    rlog("  A 'conflict group' is a set of rows sharing the same tokenised text")
    rlog("  but carrying more than one distinct Sentiment label.")

    text_label_groups = df.groupby(tok_col)["Sentiment"].nunique()
    conflict_texts    = text_label_groups[text_label_groups > 1]
    n_conflict_groups = len(conflict_texts)
    n_conflict_rows   = df[df[tok_col].isin(conflict_texts.index)].shape[0]

    rlog(f"  Total distinct text groups      : {len(text_label_groups):,}")
    rlog(f"  Groups with conflicting labels  : {n_conflict_groups:,}")
    rlog(f"  Rows in conflict groups         : {n_conflict_rows:,}")

    if n_conflict_groups > 0:
        rlog("  Top 10 conflict groups (text truncated to 60 chars):")
        conflict_detail = (
            df[df[tok_col].isin(conflict_texts.index)]
            .groupby(tok_col)["Sentiment"]
            .value_counts()
            .rename("count")
            .reset_index()
        )
        top_texts = conflict_texts.sort_values(ascending=False).head(10).index
        for txt in top_texts:
            sub = conflict_detail[conflict_detail[tok_col] == txt]
            breakdown = {r["Sentiment"]: r["count"] for _, r in sub.iterrows()}
            rlog(f"    '{str(txt)[:60]}' -> {breakdown}")
        rlog("")
        rlog("  Decision: conflict groups are NOT removed.  The StratifiedGroupKFold")
        rlog("  ensures they go into train or test as a unit.  During modelling,")
        rlog("  consider weighting or down-sampling high-conflict groups.")
    else:
        rlog("  No conflict groups found.")

    # -----------------------------------------------------------------------
    # S4  Build group and label arrays
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S4. Encode labels and build group array ---")

    le = LabelEncoder()
    y  = le.fit_transform(df["Sentiment"])
    rlog(f"  Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    rlog(f"  Class distribution:")
    for cls, enc in zip(le.classes_, le.transform(le.classes_)):
        n = (y == enc).sum()
        rlog(f"    {cls:<10} ({enc}) : {n:,}  ({n/len(y)*100:.1f}%)")

    # Group = exact tokenised text
    groups = df[tok_col].values

    # -----------------------------------------------------------------------
    # S5  StratifiedGroupKFold split
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S5. Train / test split ---")
    rlog("  StratifiedGroupKFold(n_splits=5), fold 0 as test.")
    rlog("  Groups = exact tokenised text string.")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                random_state=SPLIT_RANDOM_STATE)

    X_placeholder = np.zeros(len(df))   # SGK only needs shape, not values

    train_idx, test_idx = next(sgkf.split(X_placeholder, y, groups=groups))

    n_train = len(train_idx)
    n_test  = len(test_idx)
    rlog(f"  Train rows : {n_train:,}  ({n_train/len(df)*100:.1f}%)")
    rlog(f"  Test rows  : {n_test:,}  ({n_test/len(df)*100:.1f}%)")

    # Stratification quality: class fractions in train vs test
    rlog("  Class distribution — train vs test:")
    for cls, enc in zip(le.classes_, le.transform(le.classes_)):
        tr_pct = (y[train_idx] == enc).sum() / n_train * 100
        te_pct = (y[test_idx]  == enc).sum() / n_test  * 100
        tr_n   = (y[train_idx] == enc).sum()
        te_n   = (y[test_idx]  == enc).sum()
        rlog(f"    {cls:<10}  train: {tr_n:,} ({tr_pct:.1f}%)   "
             f"test: {te_n:,} ({te_pct:.1f}%)")

    # Stratification limitation: minority class may be under-represented
    min_cls_idx = np.argmin([np.sum(y == enc) for enc in le.transform(le.classes_)])
    min_cls     = le.classes_[min_cls_idx]
    min_cls_n   = (y == le.transform([min_cls])[0]).sum()
    rlog("")
    rlog(f"  Stratification note: '{min_cls}' is the smallest class "
         f"({min_cls_n:,} rows, {min_cls_n/len(df)*100:.1f}%).")
    rlog("  StratifiedGroupKFold attempts to preserve class fractions,")
    rlog("  but grouping by text may cause small deviations when groups")
    rlog("  are large (e.g. a text shared by 7,000+ rows is atomic).")

    # -----------------------------------------------------------------------
    # S6  Zero-overlap verification
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S6. Zero-overlap verification ---")

    train_texts = set(groups[train_idx])
    test_texts  = set(groups[test_idx])
    overlap     = train_texts & test_texts

    check(f"[{variant_name}] Zero text overlap between train and test",
          len(overlap) == 0,
          f"{len(overlap)} overlapping texts" if overlap else "")

    train_orig = set(df["original_index"].iloc[train_idx])
    test_orig  = set(df["original_index"].iloc[test_idx])
    idx_overlap = train_orig & test_orig

    check(f"[{variant_name}] Zero original_index overlap",
          len(idx_overlap) == 0,
          f"{len(idx_overlap)} overlapping indices" if idx_overlap else "")

    rlog(f"  Distinct train texts: {len(train_texts):,}")
    rlog(f"  Distinct test texts : {len(test_texts):,}")

    # -----------------------------------------------------------------------
    # S7  TF-IDF
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S7. TF-IDF vectorisation ---")
    rlog("  Fit on TRAINING texts only.  Test texts are transformed without")
    rlog("  refitting (prevents data leakage from test vocabulary).")

    train_texts_list = df[tok_col].iloc[train_idx].tolist()
    test_texts_list  = df[tok_col].iloc[test_idx].tolist()

    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = vec.fit_transform(train_texts_list)
    X_test  = vec.transform(test_texts_list)

    vocab_size = len(vec.vocabulary_)
    rlog(f"  Vocabulary size (train): {vocab_size:,}")
    rlog(f"  X_train shape          : {X_train.shape}  "
         f"nnz={X_train.nnz:,}  density={X_train.nnz/(X_train.shape[0]*X_train.shape[1]):.5f}")
    rlog(f"  X_test  shape          : {X_test.shape}  "
         f"nnz={X_test.nnz:,}  density={X_test.nnz/(X_test.shape[0]*X_test.shape[1]):.5f}")

    # Sanity: test matrix columns must equal train matrix columns
    check(f"[{variant_name}] X_train and X_test column count match",
          X_train.shape[1] == X_test.shape[1],
          f"train={X_train.shape[1]}  test={X_test.shape[1]}")

    check(f"[{variant_name}] X_train row count matches train_idx",
          X_train.shape[0] == n_train,
          f"matrix={X_train.shape[0]}  expected={n_train}")

    check(f"[{variant_name}] X_test row count matches test_idx",
          X_test.shape[0] == n_test,
          f"matrix={X_test.shape[0]}  expected={n_test}")

    # Top-10 features by mean TF-IDF weight in training set (informational)
    mean_tfidf = np.asarray(X_train.mean(axis=0)).flatten()
    top10_idx  = mean_tfidf.argsort()[-10:][::-1]
    feat_names = vec.get_feature_names_out()
    rlog(f"  Top 10 features by mean TF-IDF (training):")
    rlog("    " + "  |  ".join(f"'{feat_names[i]}' {mean_tfidf[i]:.4f}"
                               for i in top10_idx))

    # -----------------------------------------------------------------------
    # S8  Save outputs
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S8. Save outputs ---")

    var_dir = FEAT_DIR / variant_name
    var_dir.mkdir(parents=True, exist_ok=True)

    # Split indices (integer arrays into the working df, NOT original_index)
    np.save(var_dir / "train_indices.npy", train_idx)
    np.save(var_dir / "test_indices.npy",  test_idx)
    rlog(f"  Saved train_indices.npy  ({len(train_idx):,} entries)")
    rlog(f"  Saved test_indices.npy   ({len(test_idx):,} entries)")

    # Sparse matrices
    sp.save_npz(str(var_dir / "X_train.npz"), X_train)
    sp.save_npz(str(var_dir / "X_test.npz"),  X_test)
    rlog(f"  Saved X_train.npz  shape={X_train.shape}")
    rlog(f"  Saved X_test.npz   shape={X_test.shape}")

    # Label arrays
    np.save(var_dir / "y_train.npy", y[train_idx])
    np.save(var_dir / "y_test.npy",  y[test_idx])
    rlog(f"  Saved y_train.npy  ({len(train_idx):,} labels)")
    rlog(f"  Saved y_test.npy   ({len(test_idx):,} labels)")

    # Fitted vectoriser and label encoder
    with open(var_dir / "tfidf_vectorizer.pkl", "wb") as fh:
        pickle.dump(vec, fh)
    rlog(f"  Saved tfidf_vectorizer.pkl  (vocab_size={vocab_size:,})")

    with open(var_dir / "label_encoder.pkl", "wb") as fh:
        pickle.dump(le, fh)
    rlog(f"  Saved label_encoder.pkl  (classes={list(le.classes_)})")

    # -----------------------------------------------------------------------
    # S9  Round-trip reload validation
    # -----------------------------------------------------------------------
    rlog("")
    rlog("--- S9. Round-trip reload validation ---")

    tr_idx_rt  = np.load(var_dir / "train_indices.npy")
    te_idx_rt  = np.load(var_dir / "test_indices.npy")
    X_train_rt = sp.load_npz(str(var_dir / "X_train.npz"))
    X_test_rt  = sp.load_npz(str(var_dir / "X_test.npz"))
    y_train_rt = np.load(var_dir / "y_train.npy")
    y_test_rt  = np.load(var_dir / "y_test.npy")

    with open(var_dir / "tfidf_vectorizer.pkl", "rb") as fh:
        vec_rt = pickle.load(fh)
    with open(var_dir / "label_encoder.pkl", "rb") as fh:
        le_rt  = pickle.load(fh)

    check(f"[{variant_name}] train_indices round-trip",
          np.array_equal(tr_idx_rt, train_idx))
    check(f"[{variant_name}] test_indices round-trip",
          np.array_equal(te_idx_rt, test_idx))
    check(f"[{variant_name}] X_train shape round-trip",
          X_train_rt.shape == X_train.shape,
          f"reloaded={X_train_rt.shape}  original={X_train.shape}")
    check(f"[{variant_name}] X_test shape round-trip",
          X_test_rt.shape == X_test.shape,
          f"reloaded={X_test_rt.shape}  original={X_test.shape}")
    check(f"[{variant_name}] y_train round-trip",
          np.array_equal(y_train_rt, y[train_idx]))
    check(f"[{variant_name}] y_test round-trip",
          np.array_equal(y_test_rt, y[test_idx]))
    check(f"[{variant_name}] vectorizer vocab size round-trip",
          len(vec_rt.vocabulary_) == vocab_size)
    check(f"[{variant_name}] label encoder classes round-trip",
          list(le_rt.classes_) == list(le.classes_))

    rlog("")
    rlog(f"  Output directory: {var_dir}")


# ===========================================================================
# SECTION N – Overall validation summary
# ===========================================================================
rlog_section("OVERALL VALIDATION SUMMARY")

n_pass = sum(1 for _, ok, _ in _all_checks if ok)
n_fail = sum(1 for _, ok, _ in _all_checks if not ok)

rlog(f"Total checks : {len(_all_checks)}")
rlog(f"Passed       : {n_pass}")
rlog(f"Failed       : {n_fail}")
rlog("")

if n_fail:
    rlog("FAILED CHECKS:")
    for label, ok, detail in _all_checks:
        if not ok:
            rlog(f"  [FAIL] {label}  — {detail}")
else:
    rlog("ALL CHECKS PASSED.")

rlog("")
rlog("Output layout (dataset/features/<variant>/):")
rlog("  train_indices.npy     — integer row indices into the working df")
rlog("  test_indices.npy      — integer row indices into the working df")
rlog("  X_train.npz           — sparse TF-IDF matrix, train split")
rlog("  X_test.npz            — sparse TF-IDF matrix, test split")
rlog("  y_train.npy           — integer-encoded labels, train split")
rlog("  y_test.npy            — integer-encoded labels, test split")
rlog("  tfidf_vectorizer.pkl  — fitted sklearn TfidfVectorizer")
rlog("  label_encoder.pkl     — fitted sklearn LabelEncoder")
rlog("")
rlog("Next steps:")
rlog("  - Train classifiers (Logistic Regression, Naive Bayes, SVM, etc.)")
rlog("  - Evaluate using y_test and X_test")
rlog("  - Compare variant performance (review vs summary vs combined)")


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
