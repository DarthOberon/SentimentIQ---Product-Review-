"""
SentimentIQ – NLP Preprocessing  (Stage 1: tokenisation only)
==============================================================
Input  : dataset/cleaned/cleaned_reviews.csv
Outputs: dataset/preprocessed/
           variant_review.csv
           variant_summary.csv
           variant_combined.csv
           preprocessing_report.txt

What this script does
---------------------
1. Loads the cleaned dataset.
2. Excludes rows where placeholder_flag != 'ok'.
3. Prepares three text variants:
      a) Review   – the short headline column
      b) Summary  – the longer body column
      c) Combined – Review text + " " + Summary text
4. For each variant, applies:
      • Whitespace normalisation (strip + collapse runs)
      • Lowercase (already applied during cleaning; re-confirmed here)
      • Punctuation handling: removes most punctuation but PRESERVES
        apostrophes in contractions so "don't", "it's" stay intact.
      • Tokenisation: simple whitespace split after punctuation cleanup.
        Negation words (not, no, never, neither, nor, cannot, don't,
        won't, can't, isn't, aren't, wasn't, weren't, wouldn't, shouldn't,
        couldn't, didn't, doesn't, hasn't, haven't, hadn't) are NEVER
        removed and are always kept as a single token.
      • Tokens are re-joined with a single space to form a clean string.
5. Reports row counts, empty texts, unique texts and sample outputs.

What this script does NOT do
-----------------------------
- No stopword removal
- No stemming / lemmatisation
- No TF-IDF or any numeric feature extraction
- No model training or prediction
- The cleaned CSV is NEVER modified

Output format
-------------
Each output CSV contains only: index, Sentiment, tokens_<variant>
The original cleaned CSV is left untouched.
"""

import re
import sys
import string
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
sys.stdout.reconfigure(encoding="utf-8")

ROOT         = Path(__file__).parent
CLEANED_CSV  = ROOT / "dataset" / "cleaned" / "cleaned_reviews.csv"
OUT_DIR      = ROOT / "dataset" / "preprocessed"
REPORT_FILE  = OUT_DIR / "preprocessing_report.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)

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
# Negation word set
# Preserved as complete tokens; never split, removed, or altered.
# ---------------------------------------------------------------------------
NEGATION_WORDS = {
    # bare forms
    "not", "no", "never", "neither", "nor", "nobody", "nothing",
    "nowhere", "hardly", "scarcely", "barely",
    # negative contractions (apostrophe form — preserved after punct cleanup)
    "cannot", "don't", "won't", "can't", "isn't", "aren't", "wasn't",
    "weren't", "wouldn't", "shouldn't", "couldn't", "didn't", "doesn't",
    "hasn't", "haven't", "hadn't", "mightn't", "mustn't", "needn't",
    "shan't", "daren't",
}

# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------
def tokenise(text: str) -> list[str]:
    """
    Tokenise a single cleaned text string.

    Steps
    -----
    1. Lowercase (belt-and-braces; cleaning already did this).
    2. Keep apostrophes inside words so contractions stay whole
       (don't -> don't, it's -> it's).
    3. Replace every other punctuation character with a space.
    4. Collapse whitespace runs and strip.
    5. Split on whitespace.
    6. Drop empty-string tokens.

    Negation words are never removed at this stage — they come through
    the same pipeline as any other token.  Downstream stopword removal
    (a future stage) must explicitly skip the NEGATION_WORDS set.

    Returns a list of lowercase string tokens.
    """
    if not isinstance(text, str) or text.strip() == "":
        return []

    s = text.lower()

    # Replace punctuation except apostrophes inside words.
    # Strategy: temporarily protect in-word apostrophes, then strip the rest.
    # "in-word apostrophe" = preceded and followed by a letter.
    s = re.sub(r"(?<=[a-z])'(?=[a-z])", "\x00", s)   # mark with null byte

    # Remove all remaining punctuation (including standalone apostrophes)
    s = s.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # Restore protected apostrophes
    s = s.replace("\x00", "'")

    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    tokens = [t for t in s.split(" ") if t]
    return tokens


def tokens_to_string(tokens: list[str]) -> str:
    """Join a token list back to a space-separated string."""
    return " ".join(tokens)


def preprocess_series(series: pd.Series) -> pd.Series:
    """
    Apply tokenise() to every element of a Series, then rejoin to a string.
    NaN → empty string before processing.
    """
    return series.fillna("").apply(lambda t: tokens_to_string(tokenise(t)))


# ===========================================================================
# 0. LOAD
# ===========================================================================
rlog_section("0. LOAD CLEANED DATASET")

df_full = pd.read_csv(CLEANED_CSV, low_memory=False)
rlog(f"Loaded : {CLEANED_CSV}")
rlog(f"Shape  : {df_full.shape[0]:,} rows x {df_full.shape[1]} columns")

# Verify required columns
for col in ("Review", "Summary", "Sentiment", "placeholder_flag"):
    if col not in df_full.columns:
        raise ValueError(f"Required column missing: '{col}'")

rlog(f"Sentiment distribution (full cleaned dataset):")
rlog(df_full["Sentiment"].value_counts().to_string())


# ===========================================================================
# 1. FILTER – exclude placeholder rows
# ===========================================================================
rlog_section("1. FILTER – EXCLUDE PLACEHOLDER ROWS")

rlog("Keeping only rows where placeholder_flag == 'ok'.")
rlog("Reason: placeholder reviews (e.g. 'not specified', 1-3 char texts)")
rlog("  carry no linguistic sentiment signal and would add noise to the")
rlog("  preprocessed corpus.")
rlog("")

# Preserve the row position from the full cleaned CSV as 'original_index'
# BEFORE resetting so the saved outputs can be traced back to the source.
df = (df_full[df_full["placeholder_flag"] == "ok"]
      .copy()
      .reset_index(drop=False)          # keeps the old RangeIndex as a column named "index"
      .rename(columns={"index": "original_index"}))
n_removed = len(df_full) - len(df)

rlog(f"Rows in cleaned dataset   : {len(df_full):,}")
rlog(f"Rows excluded (placeholder): {n_removed:,}")
rlog(f"Rows retained              : {len(df):,}")
rlog("")
rlog("Sentiment distribution after filtering:")
rlog(df["Sentiment"].value_counts().to_string())


# ===========================================================================
# 2. BUILD TEXT VARIANTS
# ===========================================================================
rlog_section("2. BUILD TEXT VARIANTS")

rlog("Three variants are prepared:")
rlog("  a) review   – the Review column (short headline)")
rlog("  b) summary  – the Summary column (longer body text)")
rlog("  c) combined – Review + single space + Summary")
rlog("All variants inherit the already-cleaned text (lower-case, normalised")
rlog("whitespace, punctuation-collapsed, non-ASCII stripped).")
rlog("")

# Combined: concatenate with a space separator; handle NaN gracefully
df["_review_safe"]  = df["Review"].fillna("")
df["_summary_safe"] = df["Summary"].fillna("")
df["_combined_raw"] = (df["_review_safe"] + " " + df["_summary_safe"]).str.strip()

rlog("Sample raw texts before tokenisation (first 3 rows):")
for i in range(min(3, len(df))):
    rlog(f"  [{i}] Review  : {df['_review_safe'].iloc[i]!r}")
    rlog(f"  [{i}] Summary : {df['_summary_safe'].iloc[i]!r}")
    rlog(f"  [{i}] Combined: {df['_combined_raw'].iloc[i]!r}")
    rlog("")


# ===========================================================================
# 3. TOKENISE
# ===========================================================================
rlog_section("3. TOKENISATION")

rlog("Tokeniser behaviour:")
rlog("  1. Lowercase (re-confirmed)")
rlog("  2. In-word apostrophes preserved (don't -> don't)")
rlog("  3. All other punctuation replaced with spaces")
rlog("  4. Whitespace collapsed and stripped")
rlog("  5. Split on whitespace")
rlog("  6. Empty tokens discarded")
rlog("")
rlog("Negation words preserved (never removed at this stage):")
rlog("  " + ", ".join(sorted(NEGATION_WORDS)))
rlog("")
rlog("NOT applied: stopword removal, stemming, lemmatisation, TF-IDF.")
rlog("")

rlog("Tokenising variant: review ...")
df["tokens_review"]   = preprocess_series(df["_review_safe"])

rlog("Tokenising variant: summary ...")
df["tokens_summary"]  = preprocess_series(df["_summary_safe"])

rlog("Tokenising variant: combined ...")
df["tokens_combined"] = preprocess_series(df["_combined_raw"])

rlog("Tokenisation complete.")


# ===========================================================================
# 4. PER-VARIANT REPORT
# ===========================================================================
rlog_section("4. PER-VARIANT STATISTICS")

VARIANTS = {
    "review"  : "tokens_review",
    "summary" : "tokens_summary",
    "combined": "tokens_combined",
}

stats: dict[str, dict] = {}

for name, col in VARIANTS.items():
    rlog(f"--- Variant: {name.upper()} ---")

    series = df[col]

    # Word counts per row
    wc = series.str.split().str.len().fillna(0).astype(int)

    n_total   = len(series)
    n_empty   = (series.str.strip() == "").sum()
    n_nonempty= n_total - n_empty
    n_unique  = series[series.str.strip() != ""].nunique()

    rlog(f"  Total rows   : {n_total:,}")
    rlog(f"  Empty texts  : {n_empty:,}")
    rlog(f"  Non-empty    : {n_nonempty:,}")
    rlog(f"  Unique texts : {n_unique:,}")
    rlog(f"  Word count   : mean={wc.mean():.1f}  median={wc.median():.0f}  "
         f"min={wc.min()}  max={wc.max()}  p90={wc.quantile(0.9):.0f}")
    rlog("")

    # Negation word presence
    # Non-capturing group avoids the pandas str.contains "has match groups" warning
    neg_pattern = r"\b(?:" + "|".join(re.escape(w) for w in NEGATION_WORDS) + r")\b"
    n_with_negation = series.str.contains(neg_pattern, regex=True, na=False).sum()
    rlog(f"  Rows containing a negation word: {n_with_negation:,} "
         f"({n_with_negation/n_total*100:.1f}%)")
    rlog("")

    # Sample outputs
    rlog("  Sample tokenised texts (first 5 non-empty rows):")
    shown = 0
    for idx, row in df.iterrows():
        if shown >= 5:
            break
        tok = row[col]
        if tok.strip():
            rlog(f"    [{idx}]  Sentiment={row['Sentiment']}")
            rlog(f"           Input : {row['_review_safe' if name == 'review' else '_summary_safe' if name == 'summary' else '_combined_raw']!r:.100}")
            rlog(f"           Output: {tok!r:.100}")
            shown += 1
    rlog("")

    # Negation-word sample
    neg_rows = df[series.str.contains(neg_pattern, regex=True, na=False)].head(3)
    rlog(f"  Sample rows containing negation words (first 3):")
    if neg_rows.empty:
        rlog("    (none found)")
    else:
        for idx, row in neg_rows.iterrows():
            rlog(f"    [{idx}]  {row[col]!r:.110}")
    rlog("")

    stats[name] = {
        "n_total": n_total,
        "n_empty": n_empty,
        "n_nonempty": n_nonempty,
        "n_unique": n_unique,
        "wc_mean": wc.mean(),
        "wc_median": wc.median(),
        "wc_max": wc.max(),
        "n_with_negation": n_with_negation,
    }


# ===========================================================================
# 5. SAVE OUTPUT CSVs
# ===========================================================================
rlog_section("5. SAVE OUTPUT CSVs")

# Columns to carry forward: index, Sentiment, the token column, plus
# the flag columns from cleaning (useful for downstream filtering).
FLAG_COLS = [
    "rate_flag", "sentiment_flag",
    "dup_same_product_flag", "dup_cross_product_flag",
    "placeholder_flag", "rating_label_discord_flag",
]

BASE_COLS  = ["original_index", "Sentiment"] + FLAG_COLS

for name, col in VARIANTS.items():
    out_path = OUT_DIR / f"variant_{name}.csv"
    out_df = df[BASE_COLS + [col]].copy()
    # original_index is a data column; write without an extra index column
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    rlog(f"  Saved {out_path.name}  ({len(out_df):,} rows, {out_df.shape[1]} columns)")

rlog("")
rlog("Column layout of each output CSV:")
rlog("  original_index  – row position in the full cleaned CSV (0-based)")
rlog("  Sentiment       – unchanged label from cleaning")
rlog("  <flag columns>  – all 6 quality flags from cleaning (unchanged)")
rlog("  tokens_<name>   – tokenised text string for this variant")
rlog(f"  Total columns per file: {len(BASE_COLS) + 1} "
     f"(original_index + Sentiment + 6 flags + 1 token column)")


# ===========================================================================
# 6. QUICK ROUND-TRIP VERIFICATION
# ===========================================================================
rlog_section("6. ROUND-TRIP VERIFICATION")

all_ok = True
for name, col in VARIANTS.items():
    out_path = OUT_DIR / f"variant_{name}.csv"
    check_df = pd.read_csv(out_path)

    row_ok    = check_df.shape[0] == len(df)
    col_ok    = col in check_df.columns
    idx_col_ok = "original_index" in check_df.columns
    sent_ok   = check_df["Sentiment"].value_counts().equals(
                    df["Sentiment"].value_counts())
    # original_index values must match the preserved index from df_full
    idx_match = (check_df["original_index"].values == df["original_index"].values).all() \
                if idx_col_ok else False

    status = "PASS" if (row_ok and col_ok and idx_col_ok and sent_ok and idx_match) else "FAIL"
    rlog(f"  [{status}] variant_{name}.csv  "
         f"rows={check_df.shape[0]:,}  col_present={col_ok}  "
         f"original_index_col={idx_col_ok}  idx_values_match={idx_match}  "
         f"sentiment_dist_match={sent_ok}")
    if status == "FAIL":
        all_ok = False

rlog("")
rlog(f"Original cleaned CSV untouched: {CLEANED_CSV}")
orig_check = pd.read_csv(CLEANED_CSV, low_memory=False)
orig_ok = orig_check.shape == df_full.shape
rlog(f"  [{'PASS' if orig_ok else 'FAIL'}] shape {orig_check.shape} "
     f"(expected {df_full.shape})")
if not orig_ok:
    all_ok = False


# ===========================================================================
# 7. SUMMARY
# ===========================================================================
rlog_section("7. SUMMARY")

rlog(f"Rows in cleaned CSV          : {len(df_full):,}")
rlog(f"Rows excluded (placeholder)  : {n_removed:,}")
rlog(f"Rows in preprocessed output  : {len(df):,}")
rlog("")
rlog(f"{'Variant':<12}  {'Non-empty':>10}  {'Unique':>10}  "
     f"{'Median wc':>10}  {'With negation':>14}")
rlog_sep("-")
for name in VARIANTS:
    s = stats[name]
    rlog(f"{name:<12}  {s['n_nonempty']:>10,}  {s['n_unique']:>10,}  "
         f"{s['wc_median']:>10.0f}  {s['n_with_negation']:>14,}")
rlog("")
rlog("Next steps (not implemented here):")
rlog("  - Stopword removal (keep NEGATION_WORDS excluded from removal list)")
rlog("  - Stemming / lemmatisation")
rlog("  - TF-IDF vectorisation")
rlog("  - Train / validation / test split")
rlog("")
rlog(f"Overall verification: {'ALL CHECKS PASSED' if all_ok else 'ONE OR MORE CHECKS FAILED'}")


# ===========================================================================
# SAVE REPORT
# ===========================================================================
rlog_section("SAVE REPORT")

with open(REPORT_FILE, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_lines))

rlog(f"Report saved -> {REPORT_FILE}")
rlog("")

if not all_ok:
    raise SystemExit(1)

rlog("Done.")
