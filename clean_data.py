"""
SentimentIQ - Data Cleaning & Preparation Script  (v2)
=======================================================
Dataset  : Dataset-SA.csv  (Flipkart product reviews)
Output   : dataset/cleaned/cleaned_reviews.csv
Report   : dataset/cleaned/cleaning_report.txt

Constraints
-----------
- Original CSV is NEVER modified.
- No synthetic records are generated.
- Missing values are NOT invented.
- Sentiment labels are NOT changed or invented.
- No ML feature extraction, vectorisation, or model training.
- All transformations are logged to the report.

Scope note on Unicode
---------------------
This experiment is scoped to English-language review text.  Non-ASCII
characters that are not standard Latin letters or punctuation (e.g.
Devanagari, emoji, mojibake) are removed during text cleaning.  The count
of affected rows is reported in Section 4.  If multilingual support is
required in future, this step must be revisited.
"""

import hashlib
import textwrap
import sys
from pathlib import Path

import pandas as pd

# Force UTF-8 output on Windows consoles
sys.stdout.reconfigure(encoding="utf-8")

# -- Paths -------------------------------------------------------------------
ROOT         = Path(__file__).parent
SRC_CSV      = ROOT / "Dataset-SA.csv"
OUT_DIR      = ROOT / "dataset" / "cleaned"
CLEANED_CSV  = OUT_DIR / "cleaned_reviews.csv"
REPORT_FILE  = OUT_DIR / "cleaning_report.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# -- Report buffer -----------------------------------------------------------
_report_lines: list[str] = []

def rlog(*args: str) -> None:
    """Append a line to the report buffer and print it."""
    line = " ".join(str(a) for a in args)
    _report_lines.append(line)
    print(line)

def rlog_sep(char: str = "-", width: int = 72) -> None:
    rlog(char * width)

def rlog_section(title: str) -> None:
    rlog("")
    rlog_sep("=")
    rlog(f"  {title}")
    rlog_sep("=")



# ===========================================================================
# 0. SHA-256 INTEGRITY CHECK  -  original CSV
# ===========================================================================
rlog_section("0. SHA-256 INTEGRITY CHECK")

def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

_src_hash_before = sha256_file(SRC_CSV)
rlog(f"SHA-256 of {SRC_CSV.name} (before processing): {_src_hash_before}")



# ===========================================================================
# 1. LOAD
# ===========================================================================
rlog_section("1. LOAD DATASET")

raw_df = pd.read_csv(SRC_CSV)

rlog(f"Source file  : {SRC_CSV}")
rlog(f"Shape        : {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
rlog(f"Columns      : {list(raw_df.columns)}")
rlog("")
rlog("Data-types:")
for col, dtype in raw_df.dtypes.items():
    rlog(f"  {col:<20} {dtype}")

rlog("")
rlog("First 3 rows (raw):")
rlog(raw_df.head(3).to_string())


# ===========================================================================
# 2. EXACT DUPLICATE ROWS
# ===========================================================================
rlog_section("2. EXACT DUPLICATE ROWS")

n_before = len(raw_df)
df = raw_df.copy()
df = df.drop_duplicates()
n_after  = len(df)
n_dupes  = n_before - n_after

rlog(f"Rows before  : {n_before:,}")
rlog(f"Exact dupes  : {n_dupes:,}")
rlog(f"Rows after   : {n_after:,}")
rlog("")
rlog("Decision: exact duplicates removed (identical on ALL columns).")


# ===========================================================================
# 3. MISSING VALUES
# ===========================================================================
rlog_section("3. MISSING VALUES")

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
mv_df = pd.DataFrame({"missing_count": missing, "missing_%": missing_pct})
rlog(mv_df.to_string())
rlog("")

# -- 3a. product_name / product_price ----------------------------------------
rlog("-- product_name & product_price --")
rlog("  These are product metadata, not part of the review text.")
rlog("  Missing product_name or product_price does NOT invalidate a review.")
rlog("  Decision: keep rows; leave NaN as-is (they won't be model inputs).")

# -- 3b. Rate ----------------------------------------------------------------
rlog("")
rlog("-- Rate --")
rlog("  Rate is an integer 1-5 star rating.")
rlog("  Decision: do NOT impute - inventing a rating would introduce bias.")
rlog("  Rows with missing Rate will be retained with NaN so they remain")
rlog("  available for text-only modelling later.")

# -- 3c. Review --------------------------------------------------------------
rlog("")
rlog("-- Review (the main text feature) --")
n_missing_review = df["Review"].isnull().sum()
rlog(f"  Missing Review count: {n_missing_review:,}")
if n_missing_review > 0:
    rlog("  Decision: drop rows where Review is NaN - there is nothing to")
    rlog("  classify without a review text.")
    df = df[df["Review"].notna()]
    rlog(f"  Rows after dropping empty reviews: {len(df):,}")
else:
    rlog("  No missing Review values - nothing to drop.")

# -- 3d. Summary -------------------------------------------------------------
rlog("")
rlog("-- Summary --")
n_missing_summary = df["Summary"].isnull().sum()
rlog(f"  Missing Summary count: {n_missing_summary:,}")
rlog("  Decision: fill NaN Summary with empty string (''). Summary is a")
rlog("  supplementary field; its absence does not invalidate the row.")
df["Summary"] = df["Summary"].fillna("")

# -- 3e. Sentiment -----------------------------------------------------------
rlog("")
rlog("-- Sentiment --")
n_missing_sent = df["Sentiment"].isnull().sum()
rlog(f"  Missing Sentiment count: {n_missing_sent:,}")
if n_missing_sent > 0:
    rlog("  Decision: drop rows with missing Sentiment - they cannot be used")
    rlog("  for supervised learning without an imputation strategy, and we")
    rlog("  must NOT invent labels.")
    df = df[df["Sentiment"].notna()]
    rlog(f"  Rows remaining: {len(df):,}")
else:
    rlog("  No missing Sentiment values - nothing to drop.")


# ===========================================================================
# 4. TEXT CLEANING  -  Review & Summary
# ===========================================================================
rlog_section("4. TEXT CLEANING  (Review & Summary)")

# -- Unicode scope: count non-ASCII rows BEFORE cleaning --------------------
# Checked separately for Review (the main text feature) and Summary.
NON_ASCII_RE = r"[^\x00-\x7F]"

non_ascii_review_mask   = df["Review"].astype(str).str.contains(NON_ASCII_RE, regex=True, na=False)
non_ascii_summary_mask  = df["Summary"].astype(str).str.contains(NON_ASCII_RE, regex=True, na=False)
n_non_ascii_review      = non_ascii_review_mask.sum()
n_non_ascii_summary     = non_ascii_summary_mask.sum()

rlog(f"Rows with non-ASCII characters in Review  (before cleaning): {n_non_ascii_review:,}")
rlog(f"Rows with non-ASCII characters in Summary (before cleaning): {n_non_ascii_summary:,}")
rlog("Scope: this experiment targets English text.  Non-ASCII characters that")
rlog("  are not standard Latin letters or common punctuation will be removed.")
rlog("  Specifically, the cleaning regex keeps:")
rlog("    - Printable ASCII (U+0020 to U+007E)")
rlog("    - Latin Extended-A/B supplement (U+00C0 to U+024F)")
rlog("  Everything outside those ranges (Devanagari, emoji, mojibake, etc.)")
rlog("  is stripped.  This choice is DOCUMENTED here and in the report.")
rlog("  If multilingual support is required, this step must be revised.")
rlog(f"  Review rows affected  : {n_non_ascii_review:,}")
rlog(f"  Summary rows affected : {n_non_ascii_summary:,}")
rlog("")

def clean_text(series: pd.Series) -> pd.Series:
    """
    Minimal, documented text normalisation scoped to English:
      1. Cast to str (guards against stray numerics)
      2. Strip leading/trailing whitespace
      3. Collapse internal runs of whitespace to a single space
      4. Lower-case  (uniform casing for downstream NLP)
      5. Remove characters outside printable ASCII + Latin Extended-A/B.
         SCOPE NOTE: experiment is restricted to English text.
         Non-Latin scripts, emoji, and mojibake sequences are stripped.
         The count of affected rows is reported before this call.
      6. Collapse repeated punctuation runs (e.g. "!!!" -> "!")
    Nothing destructive (no stop-word removal, no stemming).
    """
    s = series.astype(str)

    # (a) strip + collapse whitespace
    s = s.str.strip()
    s = s.str.replace(r"\s+", " ", regex=True)

    # (b) lower-case
    s = s.str.lower()

    # (c) keep printable ASCII (U+0020-U+007E) and Latin Extended-A/B (U+00C0-U+024F).
    #     All other codepoints are removed.  See scope note in docstring above.
    s = s.str.replace(r"[^\x20-\x7E\u00C0-\u024F]", "", regex=True)

    # (d) collapse repeated punctuation (e.g. "!!!" -> "!")
    s = s.str.replace(r"([!?.]){2,}", r"\1", regex=True)

    return s

# Save pre-clean sample for the report
sample_before = df[["Review", "Summary"]].head(5).copy()

df["Review"]  = clean_text(df["Review"])
df["Summary"] = clean_text(df["Summary"])

rlog("Transformations applied to Review and Summary columns:")
rlog("  1. Strip leading/trailing whitespace")
rlog("  2. Collapse internal whitespace runs -> single space")
rlog("  3. Lower-case all text")
rlog("  4. Remove characters outside printable ASCII + Latin Extended-A/B")
rlog("     (see scope note; non-ASCII row count reported above)")
rlog("  5. Collapse repeated punctuation (e.g. '!!!' -> '!')")
rlog("")
rlog("Sample - before vs. after (first 5 rows):")
sample_after = df[["Review", "Summary"]].head(5)
for i in range(min(5, len(sample_before))):
    rlog(f"  Row {i}  Review before : {sample_before['Review'].iloc[i]!r}")
    rlog(f"  Row {i}  Review after  : {sample_after['Review'].iloc[i]!r}")
    rlog("")

# -- Whitespace-only reviews after cleaning ----------------------------------
rlog("-- Whitespace-only / empty reviews after text cleaning --")
empty_after_clean = (df["Review"].str.strip() == "").sum()
rlog(f"  Count: {empty_after_clean:,}")
if empty_after_clean > 0:
    rlog("  Decision: drop rows where Review reduces to empty string after cleaning.")
    df = df[df["Review"].str.strip() != ""]
    rlog(f"  Rows remaining: {len(df):,}")
else:
    rlog("  None found - no additional rows dropped.")


# ===========================================================================
# 5. Rate  -  VALIDATION
# ===========================================================================
rlog_section("5. RATE COLUMN - VALIDATION")

rlog("Expected valid range : 1 - 5 (integer)")

# Try to coerce to numeric first (catches strings like '4.5', '5.0', 'N/A')
rate_numeric = pd.to_numeric(df["Rate"], errors="coerce")

# Non-numeric entries
n_non_numeric = int(rate_numeric.isnull().sum()) - int(df["Rate"].isnull().sum())
rlog(f"Non-numeric Rate entries : {n_non_numeric:,}")

# Out-of-range after coercion
valid_mask   = rate_numeric.between(1, 5)
invalid_mask = ~valid_mask & rate_numeric.notna()
n_invalid_range = invalid_mask.sum()
rlog(f"Out-of-range Rate values : {n_invalid_range:,}")

if n_invalid_range > 0:
    rlog("  Out-of-range examples:")
    rlog(df[invalid_mask][["Rate", "Review", "Sentiment"]].head(10).to_string())

# Value counts
rlog("")
rlog("Rate value distribution (before coercion):")
rlog(df["Rate"].value_counts(dropna=False).sort_index().to_string())

# Coerce Rate to float - preserves NaN
df["Rate"] = rate_numeric

# Flag rows with out-of-range ratings (do NOT remove - they still have review text)
df["rate_flag"] = "ok"
df.loc[invalid_mask,              "rate_flag"] = "out_of_range"
df.loc[df["Rate"].isnull(),       "rate_flag"] = "missing"

rlog("")
rlog("rate_flag distribution:")
rlog(df["rate_flag"].value_counts().to_string())
rlog("")
rlog("Decision: out-of-range and missing Rates are FLAGGED (column 'rate_flag')")
rlog("  but NOT dropped. The review text is still valid for NLP.")


# ===========================================================================
# 6. Sentiment  -  VALIDATION
# ===========================================================================
rlog_section("6. SENTIMENT COLUMN - VALIDATION")

EXPECTED_LABELS = {"positive", "negative", "neutral"}

# Normalise casing for comparison (do NOT overwrite yet)
sent_lower = df["Sentiment"].str.strip().str.lower()

unexpected = ~sent_lower.isin(EXPECTED_LABELS)
n_unexpected = unexpected.sum()

rlog(f"Expected labels  : {sorted(EXPECTED_LABELS)}")
rlog(f"Unexpected labels: {n_unexpected:,}")

if n_unexpected > 0:
    rlog("  Unexpected values found:")
    rlog(df[unexpected]["Sentiment"].value_counts().to_string())
    rlog("  Decision: normalise casing to lower-case; keep all three expected labels.")
    rlog("  Rows with truly unexpected labels are FLAGGED for manual review.")
    df["sentiment_flag"] = "ok"
    df.loc[unexpected, "sentiment_flag"] = "unexpected_label"
else:
    rlog("  All Sentiment labels are within expected set.")
    df["sentiment_flag"] = "ok"

# Normalise Sentiment casing
df["Sentiment"] = sent_lower

rlog("")
rlog("Sentiment value distribution (after casing normalisation):")
rlog(df["Sentiment"].value_counts().to_string())


# ===========================================================================
# 7. DUPLICATE REVIEW TEXT
# ===========================================================================
rlog_section("7. DUPLICATE REVIEW TEXT")

# -- 7a. Same-product duplicates ---------------------------------------------
# Rows where the exact same Review text appears more than once for the SAME
# product.  These may be genuine repeat buyers or copy-paste spam.
dup_same_product = df.duplicated(subset=["product_name", "Review"], keep=False)
n_dup_same = dup_same_product.sum()
rlog(f"[same-product]  Rows sharing identical Review text for the SAME product: {n_dup_same:,}")

if n_dup_same > 0:
    rlog("  Top repeated (product_name, Review) pairs:")
    top_same = (df[dup_same_product]
                .groupby(["product_name", "Review"])
                .size()
                .reset_index(name="count")
                .sort_values("count", ascending=False)
                .head(10))
    rlog(top_same.to_string())

# -- 7b. Cross-product duplicates --------------------------------------------
# Rows where the exact same Review text appears for DIFFERENT products.
# These likely indicate generic/placeholder text or copy-paste behaviour.
# A review is "cross-product" if it appears globally more than once
# AND is NOT already flagged as same-product only.
dup_global_mask = df.duplicated(subset=["Review"], keep=False)
# Cross-product = appears globally duplicated, but NOT all occurrences are
# for the same product (i.e. the text spans at least 2 distinct products).
cross_product_reviews = (
    df[dup_global_mask]
    .groupby("Review")["product_name"]
    .nunique()
)
cross_product_text = set(cross_product_reviews[cross_product_reviews > 1].index)
dup_cross_product = df["Review"].isin(cross_product_text)
n_dup_cross = dup_cross_product.sum()

rlog("")
rlog(f"[cross-product] Rows sharing identical Review text ACROSS different products: {n_dup_cross:,}")
rlog(f"  Distinct Review texts appearing across >1 product: {len(cross_product_text):,}")

if n_dup_cross > 0:
    rlog("  Top cross-product Review texts (by occurrence count):")
    top_cross = (df[dup_cross_product]
                 .groupby("Review")
                 .size()
                 .reset_index(name="count")
                 .sort_values("count", ascending=False)
                 .head(10))
    rlog(top_cross.to_string())

rlog("")
rlog("Decision: both duplicate types are flagged separately but NOT removed.")
rlog("  They may represent genuine repeat purchases, placeholder text, or")
rlog("  copy-paste behaviour; domain-expert adjudication is required.")
rlog("  Flags added:")
rlog("    dup_same_product_flag  : review text repeated for the same product")
rlog("    dup_cross_product_flag : review text repeated across different products")

df["dup_same_product_flag"]  = dup_same_product.map({True: "dup_same_product", False: "ok"})
df["dup_cross_product_flag"] = dup_cross_product.map({True: "dup_cross_product", False: "ok"})


# ===========================================================================
# 8. PLACEHOLDER / GENERIC REVIEW INVESTIGATION
# ===========================================================================
rlog_section("8. PLACEHOLDER / GENERIC REVIEW INVESTIGATION")

# Define known placeholder / non-informative review texts.
# These are values that contain no genuine sentiment signal.
PLACEHOLDER_EXACT = {
    "not specified", "n/a", "na", "none", "nil", "no review",
    "no comment", "not available", "-", "--", ".", "..",
}

# Normalise Review text to lower-case stripped form for matching
review_norm = df["Review"].str.strip().str.lower()

# (a) Exact-match placeholders
exact_ph_mask = review_norm.isin(PLACEHOLDER_EXACT)
n_exact_ph    = exact_ph_mask.sum()

# (b) Very short reviews (1-3 characters after stripping) are likely noise
short_mask = review_norm.str.len().between(1, 3)
n_short    = short_mask.sum()

# Combined placeholder flag
placeholder_mask = exact_ph_mask | short_mask
n_placeholder    = placeholder_mask.sum()

rlog(f"Exact-match placeholder reviews (e.g. 'not specified', 'n/a'): {n_exact_ph:,}")
rlog(f"Very short reviews (1-3 chars):                                 {n_short:,}")
rlog(f"Total placeholder / near-empty reviews:                         {n_placeholder:,}")
rlog("")

if n_placeholder > 0:
    rlog("Sentiment distribution within placeholder reviews:")
    rlog(df[placeholder_mask]["Sentiment"].value_counts().to_string())
    rlog("")
    rlog("Top placeholder Review values by frequency:")
    rlog(review_norm[placeholder_mask].value_counts().head(15).to_string())
    rlog("")

rlog("Decision: placeholder reviews are FLAGGED via 'placeholder_flag' but NOT")
rlog("  removed.  They may still carry a valid Sentiment label (e.g. a buyer")
rlog("  who gave 1 star and left 'not specified' is implicitly negative).")
rlog("  Downstream NLP stages should consider excluding or down-weighting them.")

df["placeholder_flag"] = "ok"
df.loc[exact_ph_mask,  "placeholder_flag"] = "placeholder_text"
df.loc[short_mask,     "placeholder_flag"] = "too_short"
# If both conditions match, the exact-match label takes priority
df.loc[exact_ph_mask & short_mask, "placeholder_flag"] = "placeholder_text"


# ===========================================================================
# 9. LABEL PROVENANCE INVESTIGATION
# ===========================================================================
rlog_section("9. LABEL PROVENANCE INVESTIGATION")

rlog("Context")
rlog("-------")
rlog("The original label-generation methodology is UNVERIFIED.  The dataset")
rlog("source does not document how Sentiment labels were assigned.  Two")
rlog("common strategies exist:")
rlog("  (A) Rating-derived: labels were assigned programmatically from the")
rlog("      star rating (e.g. 4-5 -> positive, 1-2 -> negative, 3 -> neutral).")
rlog("  (B) Human-annotated: labels reflect the sentiment of the review text,")
rlog("      independent of the star rating.")
rlog("")
rlog("IMPORTANT DISTINCTION")
rlog("---------------------")
rlog("  Rating-derived labels are NOT direct target leakage in themselves.")
rlog("  Leakage only occurs if the Rate column is used as a model INPUT feature")
rlog("  alongside those labels.  If Rate is excluded from the feature set,")
rlog("  the model learns from text -> label, which is valid even if labels")
rlog("  were originally derived from ratings.")
rlog("  The concern is about LABEL QUALITY (do labels reflect text sentiment?)")
rlog("  rather than leakage in the strict ML sense.")
rlog("")

# Cross-tabulate Rate vs Sentiment
ct = pd.crosstab(df["Rate"], df["Sentiment"], margins=True)
rlog("Cross-tabulation: Rate x Sentiment")
rlog(ct.to_string())
rlog("")

# Per-rating label breakdown
rlog("Label breakdown per star rating:")
for rate_val in sorted(df["Rate"].dropna().unique()):
    sub   = df[df["Rate"] == rate_val]
    n_pos = (sub["Sentiment"] == "positive").sum()
    n_neg = (sub["Sentiment"] == "negative").sum()
    n_neu = (sub["Sentiment"] == "neutral").sum()
    pct_p = n_pos / len(sub) * 100
    pct_n = n_neg / len(sub) * 100
    pct_u = n_neu / len(sub) * 100
    rlog(f"  Rate {int(rate_val):1d}  pos={pct_p:5.1f}%  neg={pct_n:5.1f}%  neu={pct_u:5.1f}%  (n={len(sub):,})")

rlog("")
rlog("Observations (correlational, not conclusive)")
rlog("--------------------------------------------")
rlog("  * Ratings 4-5 are strongly correlated with 'positive' labels (~92-97%).")
rlog("  * Ratings 1-2 are strongly correlated with 'negative' labels (~73-88%).")
rlog("  * Rating 3 is split across all three labels, suggesting a possible")
rlog("    manual annotation decision point.")
rlog("  * This pattern is CONSISTENT WITH but does not PROVE rating-derived")
rlog("    labelling.  A human annotator reading negative-language 5-star reviews")
rlog("    could also produce a minority of high-rate/negative-label rows.")
rlog("  * The original methodology is unverified.  Treat these as a strong")
rlog("    correlation, not confirmed evidence of programmatic derivation.")
rlog("")

# Conflict detection: low rating + positive label  /  high rating + negative label
conflict_low_pos  = df[(df["Rate"].notna()) & (df["Rate"] <= 2) & (df["Sentiment"] == "positive")]
conflict_high_neg = df[(df["Rate"].notna()) & (df["Rate"] >= 4) & (df["Sentiment"] == "negative")]

rlog(f"Rating-label discordances - low rating (<=2) with 'positive' label : {len(conflict_low_pos):,}")
rlog(f"Rating-label discordances - high rating (>=4) with 'negative' label: {len(conflict_high_neg):,}")
rlog("")
rlog("Note: discordant rows exist under BOTH strategies:")
rlog("  - Under strategy A, they would be labelling errors.")
rlog("  - Under strategy B, they may be genuine (sarcasm, mixed review).")
rlog("  Without confirmed label provenance, do NOT delete or relabel them.")

if len(conflict_low_pos) > 0:
    rlog("")
    rlog("  Low-rating / positive label sample (first 5):")
    rlog(conflict_low_pos[["Rate", "Review", "Summary", "Sentiment"]].head(5).to_string())

if len(conflict_high_neg) > 0:
    rlog("")
    rlog("  High-rating / negative label sample (first 5):")
    rlog(conflict_high_neg[["Rate", "Review", "Summary", "Sentiment"]].head(5).to_string())

rlog("")
rlog("Decision: discordances are FLAGGED via 'rating_label_discord_flag'.")
rlog("  They are NOT dropped or relabelled.")
df["rating_label_discord_flag"] = "ok"
df.loc[conflict_low_pos.index,  "rating_label_discord_flag"] = "low_rate_positive"
df.loc[conflict_high_neg.index, "rating_label_discord_flag"] = "high_rate_negative"


# ===========================================================================
# 10. SENTIMENT DISTRIBUTION  -  BEFORE vs. AFTER
# ===========================================================================
rlog_section("10. SENTIMENT DISTRIBUTION - BEFORE vs. AFTER CLEANING")

orig_dist  = raw_df["Sentiment"].str.strip().str.lower().value_counts(dropna=False)
clean_dist = df["Sentiment"].value_counts(dropna=False)

dist_df = pd.DataFrame({
    "original_count"  : orig_dist,
    "cleaned_count"   : clean_dist,
}).fillna(0).astype(int)
dist_df["delta"] = dist_df["cleaned_count"] - dist_df["original_count"]

rlog(dist_df.to_string())
rlog("")
rlog(f"Total rows  -  original: {len(raw_df):,}  |  cleaned: {len(df):,}  |  delta: {len(df)-len(raw_df):,}")
rlog("")
rlog("Note: class proportions changed modestly after cleaning because rows")
rlog("  were removed (missing Review text and exact duplicates).  The majority")
rlog("  class (positive) shrank slightly in relative share, while negative and")
rlog("  neutral shares increased slightly.  No class was selectively removed.")
rlog("  Positive:negative:neutral ratios before and after are compared below:")
for label in ["positive", "negative", "neutral"]:
    orig_pct  = dist_df.loc[label, "original_count"] / len(raw_df) * 100 if label in dist_df.index else 0
    clean_pct = dist_df.loc[label, "cleaned_count"]  / len(df)     * 100 if label in dist_df.index else 0
    delta_pct = clean_pct - orig_pct
    rlog(f"  {label:<10}  original: {orig_pct:5.1f}%  |  cleaned: {clean_pct:5.1f}%  |  change: {delta_pct:+.1f}pp")


# ===========================================================================
# 11. FINAL SHAPE & FLAG SUMMARY
# ===========================================================================
rlog_section("11. FINAL SHAPE & FLAG SUMMARY")

FLAG_COLS = [
    "rate_flag",
    "sentiment_flag",
    "dup_same_product_flag",
    "dup_cross_product_flag",
    "placeholder_flag",
    "rating_label_discord_flag",
]

rlog(f"Final cleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
rlog(f"Columns: {list(df.columns)}")
rlog("")
rlog("Flag column summary:")
for flag_col in FLAG_COLS:
    rlog(f"  {flag_col}:")
    rlog("  " + df[flag_col].value_counts().to_string().replace("\n", "\n  "))
    rlog("")


# ===========================================================================
# 12. REMAINING DATA-QUALITY CONCERNS & READINESS RECOMMENDATION
# ===========================================================================
rlog_section("12. REMAINING CONCERNS & READINESS RECOMMENDATION")

concerns = textwrap.dedent("""
  REMAINING DATA-QUALITY CONCERNS
  --------------------------------
  1. LABEL PROVENANCE UNVERIFIED
     A strong correlation exists between star ratings and Sentiment labels
     (97% of 5-star reviews are labelled 'positive'; 88% of 1-star reviews
     are labelled 'negative').  This is consistent with rating-derived
     labelling, but the original methodology is UNVERIFIED.  It is also
     consistent with human annotators accurately labelling predominantly
     positive 5-star reviews.

     IMPORTANT: rating-derived labels do not constitute target leakage
     unless the Rate column is included as a model input feature.
     If Rate is excluded from the feature set, the model learns from
     text -> label, which remains valid regardless of how labels were
     generated.  The concern is label QUALITY, not leakage in the strict
     ML sense.

     Recommendation: Either confirm the label-generation methodology with
     the dataset source, or treat labels as 'rating-correlated annotations'
     and document that constraint explicitly.

  2. RATING-LABEL DISCORDANCES (flagged, not removed)
     Rows exist where a 1-2 star review carries a 'positive' label, or a
     4-5 star review carries a 'negative' label.  Under a rating-derivation
     model these would be errors; under human annotation they may be
     legitimate (sarcasm, mixed sentiment).  Flagged as
     'rating_label_discord_flag'; NOT relabelled or deleted.

  3. DUPLICATE REVIEW TEXT (flagged, not removed)
     - same-product duplicates : see 'dup_same_product_flag'
     - cross-product duplicates: see 'dup_cross_product_flag'
     If left in training data, they can inflate model confidence.
     Consider deduplication per (product, review) for training splits.

  4. PLACEHOLDER / GENERIC REVIEWS (flagged, not removed)
     Reviews such as 'not specified' or single-character entries carry no
     linguistic sentiment signal.  Flagged as 'placeholder_flag'.
     Downstream NLP stages should consider excluding or down-weighting them.

  5. CLASS IMBALANCE
     Positive reviews account for ~79% of the cleaned dataset.  Without
     class-weighting or resampling, a classifier will be biased toward
     the majority class.

  6. NOISY / NON-STANDARD LANGUAGE
     Reviews contain phonetic spellings (e.g. 'awsm'), run-together words,
     and minimal punctuation.  Requires spell-correction or subword
     tokenisation at the NLP preprocessing stage.

  7. UNICODE SCOPE RESTRICTION
     This cleaning run removes non-ASCII characters outside Latin Extended-A/B
     (see Section 4 for affected row count).  If multilingual reviews exist
     (e.g. Hindi in Devanagari script), they will have their non-Latin
     characters stripped.  Review the non-ASCII count; if significant,
     consider a multilingual tokeniser or a separate pipeline.

  8. PRODUCT-NAME ENCODING ARTEFACTS
     Product names contain replacement characters from a UTF-8/cp1252
     mismatch.  This does not affect the review text columns.

  READINESS FOR NEXT STAGE (NLP PREPROCESSING)
  ---------------------------------------------
  [OK] Exact duplicates removed.
  [OK] Missing values handled with documented rationale.
  [OK] Text normalised (lower-case, whitespace, Unicode scope documented).
  [OK] Rate validated and flagged.
  [OK] Sentiment casing normalised; original labels unchanged.
  [OK] Duplicate reviews flagged with two separate flags.
  [OK] Placeholder / generic reviews flagged separately.
  [OK] Rating-label discordances flagged (not relabelled).
  [OK] Label provenance noted as unverified with nuanced discussion.
  [OK] Original CSV untouched.

  VERDICT: The dataset is CONDITIONALLY READY for NLP preprocessing.
  Before supervised training, explicitly document the label provenance
  uncertainty (concern #1) and exclude the Rate column from model inputs.
  Use the flag columns to selectively filter rows for each experimental run.
""")
rlog(concerns)


# ===========================================================================
# 13. SAVE CLEANED CSV
# ===========================================================================
rlog_section("13. SAVE CLEANED CSV")

df.to_csv(CLEANED_CSV, index=False, encoding="utf-8")
rlog(f"Cleaned CSV saved -> {CLEANED_CSV}")
rlog("(Report will be written AFTER validation completes — see Section 14.)")


# ===========================================================================
# 14. FINAL VALIDATION - ROUND-TRIP LOAD & INTEGRITY CHECKS
# ===========================================================================
rlog_section("14. FINAL VALIDATION - ROUND-TRIP LOAD & INTEGRITY CHECKS")

_validation_failures: list[str] = []

def vcheck(condition: bool, label: str, detail: str = "") -> None:
    """Record a validation check; append to failures list if it fails."""
    status = "PASS" if condition else "FAIL"
    msg    = f"  [{status}] {label}"
    if detail:
        msg += f"  ({detail})"
    rlog(msg)
    if not condition:
        _validation_failures.append(label)

val_df = pd.read_csv(CLEANED_CSV, low_memory=False)

rlog(f"Re-loaded cleaned CSV from: {CLEANED_CSV}")
rlog(f"Shape: {val_df.shape[0]:,} rows x {val_df.shape[1]} columns")
rlog("")

# -- 14a. SHA-256: original file still matches pre-processing hash -----------
rlog("-- 14a. SHA-256 integrity of original CSV --")
_src_hash_after = sha256_file(SRC_CSV)
hash_match = (_src_hash_after == _src_hash_before)
vcheck(hash_match, "Original CSV SHA-256 unchanged",
       f"before={_src_hash_before[:16]}...  after={_src_hash_after[:16]}...")
rlog("")

# -- 14b. Dimension checks ---------------------------------------------------
rlog("-- 14b. Dimension checks --")
expected_rows = len(df)
expected_cols = len(df.columns)
vcheck(val_df.shape[0] == expected_rows, "Row count matches",
       f"expected {expected_rows:,}, got {val_df.shape[0]:,}")
vcheck(val_df.shape[1] == expected_cols, "Column count matches",
       f"expected {expected_cols}, got {val_df.shape[1]}")
rlog("")

# -- 14c. Expected columns present -------------------------------------------
rlog("-- 14c. Expected columns present --")
expected_cols_list = list(df.columns)
missing_cols = [c for c in expected_cols_list if c not in val_df.columns]
extra_cols   = [c for c in val_df.columns if c not in expected_cols_list]
vcheck(len(missing_cols) == 0, "No expected columns missing",
       f"missing: {missing_cols}" if missing_cols else "")
vcheck(len(extra_cols) == 0, "No unexpected extra columns",
       f"extra: {extra_cols}" if extra_cols else "")
rlog(f"  Columns: {list(val_df.columns)}")
rlog("")

# -- 14d. Per-flag value-count comparison ------------------------------------
rlog("-- 14d. Flag column value-count comparison (in-memory vs reloaded) --")
for flag_col in FLAG_COLS:
    mem_vc  = df[flag_col].value_counts().sort_index()
    file_vc = val_df[flag_col].value_counts().sort_index() if flag_col in val_df.columns else None
    if file_vc is None:
        vcheck(False, f"{flag_col} present in reloaded file", "column missing")
        continue
    counts_match = mem_vc.equals(file_vc)
    vcheck(counts_match, f"{flag_col} value counts match",
           "" if counts_match else f"in-memory={mem_vc.to_dict()}  file={file_vc.to_dict()}")
    if counts_match:
        rlog(f"    " + "  ".join(f"{k}:{v}" for k, v in mem_vc.items()))
rlog("")

# -- 14e. Sentiment distribution comparison ----------------------------------
rlog("-- 14e. Sentiment distribution comparison (in-memory vs reloaded) --")
mem_sent  = df["Sentiment"].value_counts().sort_index()
file_sent = val_df["Sentiment"].value_counts().sort_index()
sent_match = mem_sent.equals(file_sent)
vcheck(sent_match, "Sentiment value counts match",
       "" if sent_match else f"in-memory={mem_sent.to_dict()}  file={file_sent.to_dict()}")
if sent_match:
    rlog("    " + "  ".join(f"{k}:{v}" for k, v in mem_sent.items()))
rlog("")

# -- 14f. Missing value check ------------------------------------------------
rlog("-- 14f. Missing value check (reloaded file) --")
mv_check = val_df.isnull().sum()
mv_nonzero = mv_check[mv_check > 0]
rlog("  Columns with missing values in reloaded file:")
if mv_nonzero.empty:
    rlog("  (none — only Rate and Summary were expected to have NaN)")
else:
    rlog("  " + mv_nonzero.to_string().replace("\n", "\n  "))
# Rate (3 missing) and Summary (8 missing) are expected — only fail on
# unexpected columns (flags, Sentiment, Review)
unexpected_mv_cols = [c for c in mv_nonzero.index
                      if c not in ("Rate", "Summary", "product_price", "product_name")]
vcheck(len(unexpected_mv_cols) == 0, "No unexpected missing values",
       f"unexpected NaN in: {unexpected_mv_cols}" if unexpected_mv_cols else "")
rlog("")

# -- Overall result ----------------------------------------------------------
rlog("=" * 72)
if not _validation_failures:
    rlog("VALIDATION RESULT: ALL CHECKS PASSED.")
else:
    rlog(f"VALIDATION RESULT: {len(_validation_failures)} CHECK(S) FAILED:")
    for f in _validation_failures:
        rlog(f"  - {f}")
rlog("=" * 72)


# ===========================================================================
# 15. SAVE REPORT  (written after validation so report is complete)
# ===========================================================================
rlog_section("15. SAVE REPORT")

with open(REPORT_FILE, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_report_lines))
rlog(f"Cleaning report saved -> {REPORT_FILE}")

rlog("")
if _validation_failures:
    rlog(f"Exiting with non-zero status: {len(_validation_failures)} validation failure(s).")
    raise SystemExit(1)

rlog("Done.")
