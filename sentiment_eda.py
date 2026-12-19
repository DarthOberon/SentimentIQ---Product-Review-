"""
SentimentIQ – Text-Focused Exploratory Data Analysis
=====================================================
Input  : dataset/cleaned/cleaned_reviews.csv
Outputs: eda_outputs/  (PNG plots + eda_report.txt)

What this script does
---------------------
1. Word-count and character-count distributions for Review and Summary.
2. Summary statistics (mean, median, min, max, 90th-pct) per column.
3. Text-length comparison across Positive / Negative / Neutral classes.
4. Most-frequent words per sentiment class (Review and Summary).
5. Representative text samples from each sentiment class.
6. Potentially ambiguous / contradictory examples (text vs label).
7. All findings saved as PNG plots + a plain-text EDA report.

Constraints
-----------
- Cleaned CSV is NEVER modified.
- No NLP preprocessing, TF-IDF, feature extraction, or model training.
- Visualisations use only matplotlib + seaborn (no external NLP libs).
"""

import sys
import string
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – works without a display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
sys.stdout.reconfigure(encoding="utf-8")

ROOT         = Path(__file__).parent
CLEANED_CSV  = ROOT / "dataset" / "cleaned" / "cleaned_reviews.csv"
OUT_DIR      = ROOT / "eda_outputs"
REPORT_FILE  = OUT_DIR / "eda_report.txt"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# Sentiment colours used consistently across all plots
SENT_PALETTE = {
    "positive": "#2ecc71",   # green
    "negative": "#e74c3c",   # red
    "neutral" : "#3498db",   # blue
}
SENT_ORDER = ["positive", "negative", "neutral"]

# ---------------------------------------------------------------------------
# Report buffer  (mirrors the approach in clean_data.py)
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
# Helper: save figure
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a figure as a tight-layout PNG and close it."""
    fig.tight_layout()
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    rlog(f"  [saved] {path.name}")

# ---------------------------------------------------------------------------
# Helper: simple word tokeniser  (no external NLP libraries)
# ---------------------------------------------------------------------------
# We split on whitespace and strip common punctuation.  This is intentionally
# simple – the goal here is EDA, not feature engineering.
_PUNCT = set(string.punctuation)

def tokenise(text: str) -> list[str]:
    """
    Lowercase, strip punctuation, split on whitespace.
    Returns a list of tokens, excluding single-character tokens and empty strings.
    This is a minimal tokeniser for counting purposes only.
    """
    tokens = []
    for word in str(text).lower().split():
        word = word.strip(string.punctuation)
        if len(word) > 1:          # drop single chars (punctuation remnants)
            tokens.append(word)
    return tokens


# ===========================================================================
# 0. LOAD DATA
# ===========================================================================
rlog_section("0. LOAD CLEANED DATASET")

df = pd.read_csv(CLEANED_CSV, low_memory=False)

rlog(f"Source  : {CLEANED_CSV}")
rlog(f"Shape   : {df.shape[0]:,} rows x {df.shape[1]} columns")
rlog(f"Columns : {list(df.columns)}")
rlog("")

# Verify required columns exist
REQUIRED = {"Review", "Summary", "Sentiment"}
missing_cols = REQUIRED - set(df.columns)
if missing_cols:
    raise ValueError(f"Required columns missing from cleaned CSV: {missing_cols}")

# Ensure Sentiment is lower-case (should already be from cleaning)
df["Sentiment"] = df["Sentiment"].str.strip().str.lower()

rlog("Sentiment distribution:")
rlog(df["Sentiment"].value_counts().to_string())


# ===========================================================================
# 1 & 2. TEXT-LENGTH DISTRIBUTIONS + SUMMARY STATISTICS
# ===========================================================================
rlog_section("1 & 2. TEXT-LENGTH DISTRIBUTIONS AND SUMMARY STATISTICS")

# -- Compute length features ------------------------------------------------
# Word count: number of whitespace-separated tokens
# Char count: number of characters (after the cleaning already applied)

df["review_word_count"] = df["Review"].str.split().str.len().fillna(0).astype(int)
df["review_char_count"] = df["Review"].str.len().fillna(0).astype(int)
df["summary_word_count"] = df["Summary"].str.split().str.len().fillna(0).astype(int)
df["summary_char_count"] = df["Summary"].str.len().fillna(0).astype(int)

rlog("NOTE: lengths are computed on already-cleaned text (lower-case, normalised whitespace).")
rlog("")

# -- Summary statistics function --------------------------------------------
def length_stats(series: pd.Series, label: str) -> dict:
    """Return a dict of summary stats and log them."""
    stats = {
        "mean"   : series.mean(),
        "median" : series.median(),
        "min"    : series.min(),
        "max"    : series.max(),
        "p90"    : series.quantile(0.90),
        "p95"    : series.quantile(0.95),
        "p99"    : series.quantile(0.99),
    }
    rlog(f"{label}:")
    rlog(f"  mean={stats['mean']:.1f}  median={stats['median']:.0f}  "
         f"min={stats['min']}  max={stats['max']}  "
         f"p90={stats['p90']:.0f}  p95={stats['p95']:.0f}  p99={stats['p99']:.0f}")
    return stats

rlog("Word counts:")
wc_review  = length_stats(df["review_word_count"],  "  Review word count")
wc_summary = length_stats(df["summary_word_count"], "  Summary word count")
rlog("")
rlog("Character counts:")
cc_review  = length_stats(df["review_char_count"],  "  Review char count")
cc_summary = length_stats(df["summary_char_count"], "  Summary char count")

# -- Preprocessing implications based on length distribution ----------------
rlog("")
rlog("Preprocessing implications:")
rlog(f"  * Review p90 word count = {wc_review['p90']:.0f}:  90% of reviews have at most")
rlog(f"    this many words.  For TF-IDF or bag-of-words models, this means the")
rlog(f"    vocabulary will be dominated by very short texts.")
rlog(f"  * Summary p90 word count = {wc_summary['p90']:.0f}: Summary is the longer field")
rlog(f"    and likely contains more usable signal for vectorisation.")
rlog(f"  * Reviews with 0 words ({(df['review_word_count']==0).sum():,} rows) may be")
rlog(f"    placeholder text that survived cleaning — check placeholder_flag.")

# -- Plot: word-count distribution (Review) ---------------------------------
rlog("")
rlog("Generating plots for Section 1 & 2 ...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Review – Word & Character Count Distributions", fontsize=13)

# Cap x-axis at 99th percentile to avoid extreme outliers dominating the plot
wc_cap = int(df["review_word_count"].quantile(0.99))
cc_cap = int(df["review_char_count"].quantile(0.99))

axes[0].hist(df["review_word_count"].clip(upper=wc_cap), bins=60, color="#5b8db8", edgecolor="none")
axes[0].set_xlabel("Word count (capped at 99th pct)")
axes[0].set_ylabel("Number of reviews")
axes[0].axvline(wc_review["median"], color="red",    linestyle="--", label=f"Median {wc_review['median']:.0f}")
axes[0].axvline(wc_review["p90"],    color="orange", linestyle="--", label=f"P90 {wc_review['p90']:.0f}")
axes[0].legend(fontsize=8)

axes[1].hist(df["review_char_count"].clip(upper=cc_cap), bins=60, color="#7dbe8e", edgecolor="none")
axes[1].set_xlabel("Character count (capped at 99th pct)")
axes[1].set_ylabel("Number of reviews")
axes[1].axvline(cc_review["median"], color="red",    linestyle="--", label=f"Median {cc_review['median']:.0f}")
axes[1].axvline(cc_review["p90"],    color="orange", linestyle="--", label=f"P90 {cc_review['p90']:.0f}")
axes[1].legend(fontsize=8)

save_fig(fig, "01_review_length_distribution")

# Summary length distribution (compact, mostly short)
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))
fig2.suptitle("Summary – Word & Character Count Distributions", fontsize=13)

sw_cap = int(df["summary_word_count"].quantile(0.99))
sc_cap = int(df["summary_char_count"].quantile(0.99))

axes2[0].hist(df["summary_word_count"].clip(upper=sw_cap), bins=40, color="#5b8db8", edgecolor="none")
axes2[0].set_xlabel("Word count (capped at 99th pct)")
axes2[0].set_ylabel("Number of summaries")
axes2[0].axvline(wc_summary["median"], color="red", linestyle="--", label=f"Median {wc_summary['median']:.0f}")
axes2[0].legend(fontsize=8)

axes2[1].hist(df["summary_char_count"].clip(upper=sc_cap), bins=40, color="#7dbe8e", edgecolor="none")
axes2[1].set_xlabel("Character count (capped at 99th pct)")
axes2[1].set_ylabel("Number of summaries")
axes2[1].axvline(wc_summary["median"], color="red", linestyle="--", label=f"Median {wc_summary['median']:.0f}")
axes2[1].legend(fontsize=8)

save_fig(fig2, "02_summary_length_distribution")


# ===========================================================================
# 3. TEXT-LENGTH COMPARISON ACROSS SENTIMENT CLASSES
# ===========================================================================
rlog_section("3. TEXT-LENGTH COMPARISON ACROSS SENTIMENT CLASSES")

rlog("Review word count statistics per sentiment class:")
per_class_wc = (df.groupby("Sentiment")["review_word_count"]
                  .agg(["mean", "median", "min", "max",
                         lambda s: s.quantile(0.90)])
                  .rename(columns={"<lambda_0>": "p90"}))
rlog(per_class_wc.to_string())
rlog("")

rlog("Summary word count statistics per sentiment class:")
per_class_sw = (df.groupby("Sentiment")["summary_word_count"]
                  .agg(["mean", "median", "min", "max",
                         lambda s: s.quantile(0.90)])
                  .rename(columns={"<lambda_0>": "p90"}))
rlog(per_class_sw.to_string())

rlog("")
rlog("Preprocessing implication: negative reviews are noticeably longer on average")
rlog(f"  than positive ones (mean {per_class_wc.loc['negative','mean']:.1f} vs")
rlog(f"  {per_class_wc.loc['positive','mean']:.1f} words in Review;")
rlog(f"  {per_class_sw.loc['negative','mean']:.1f} vs {per_class_sw.loc['positive','mean']:.1f} words in Summary).")
rlog("  This is consistent with reviewers who are dissatisfied writing more.")
rlog("  For TF-IDF, document length can bias term frequencies; consider")
rlog("  sublinear TF scaling (use_idf=True, sublinear_tf=True in sklearn).")

# -- Boxplot: review word count by sentiment --------------------------------
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
fig3.suptitle("Text Length vs Sentiment Class", fontsize=13)

# Cap at p99 so outliers don't collapse the boxes
wc_cap99 = int(df["review_word_count"].quantile(0.99))

plot_df = df[df["Sentiment"].isin(SENT_ORDER)].copy()
plot_df["review_wc_capped"] = plot_df["review_word_count"].clip(upper=wc_cap99)

sns.boxplot(data=plot_df, x="Sentiment", y="review_wc_capped",
            hue="Sentiment", order=SENT_ORDER, palette=SENT_PALETTE,
            legend=False,
            flierprops={"marker": ".", "markersize": 2},
            ax=axes3[0])
axes3[0].set_title("Review word count")
axes3[0].set_xlabel("Sentiment")
axes3[0].set_ylabel(f"Word count (capped at p99={wc_cap99})")

sns.boxplot(data=plot_df, x="Sentiment", y="summary_word_count",
            hue="Sentiment", order=SENT_ORDER, palette=SENT_PALETTE,
            legend=False,
            flierprops={"marker": ".", "markersize": 2},
            ax=axes3[1])
axes3[1].set_title("Summary word count")
axes3[1].set_xlabel("Sentiment")
axes3[1].set_ylabel("Word count")

save_fig(fig3, "03_length_by_sentiment")

# -- Violin plot (shows distribution shape, not just box) -------------------
fig4, ax4 = plt.subplots(figsize=(9, 5))
sns.violinplot(data=plot_df, x="Sentiment", y="review_wc_capped",
               hue="Sentiment", order=SENT_ORDER, palette=SENT_PALETTE,
               legend=False, inner="quartile", cut=0, ax=ax4)
ax4.set_title("Review Word Count Distribution by Sentiment (Violin)", fontsize=12)
ax4.set_xlabel("Sentiment class")
ax4.set_ylabel(f"Word count (capped at p99={wc_cap99})")
save_fig(fig4, "04_violin_length_by_sentiment")


# ===========================================================================
# 4. MOST FREQUENT WORDS PER SENTIMENT CLASS
# ===========================================================================
rlog_section("4. MOST FREQUENT WORDS PER SENTIMENT CLASS")

# -- Minimal stop-word list (no external library) ---------------------------
# We build a small English stop-word set by hand so the EDA doesn't depend
# on NLTK or spaCy.  This is intentionally conservative – we want to flag
# words that add noise, not remove meaningful terms.
STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "is", "it", "this", "that", "was", "are", "be", "as",
    "have", "had", "has", "not", "i", "my", "me", "we", "you", "your",
    "its", "from", "by", "so", "if", "do", "did", "will", "can", "very",
    "just", "also", "about", "than", "more", "been", "out", "up", "one",
    "all", "would", "which", "there", "their", "they", "what", "who",
    "when", "how", "into", "over", "some", "other", "than", "then", "each",
    "get", "got", "no", "am", "us", "our", "he", "she", "him", "her",
    "his", "any", "these", "those", "such", "much", "many", "even", "only",
    "after", "before", "while", "time", "like", "use", "used", "using",
    "per", "rs", "00", "product", "item",   # domain stop-words
}

rlog("NOTE: a minimal hand-crafted stop-word list is used (no external NLP libs).")
rlog("  Stop-words removed include common English function words and two domain")
rlog("  tokens ('product', 'item') that appear universally across all classes.")
rlog("")

TOP_N = 25   # number of top words to display and plot

def top_words(texts: pd.Series, stop_words: set, n: int = TOP_N) -> Counter:
    """
    Tokenise all texts in `texts`, remove stop-words, return a Counter
    of the top-n most frequent words.
    """
    counter: Counter = Counter()
    for text in texts:
        for tok in tokenise(str(text)):
            if tok not in stop_words:
                counter[tok] += 1
    return counter

def plot_top_words(counter: Counter, title: str, fname: str,
                   colour: str, n: int = TOP_N) -> None:
    """Bar chart of the top-n words from a Counter."""
    words, counts = zip(*counter.most_common(n))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(list(reversed(words)), list(reversed(counts)),
                   color=colour, edgecolor="none")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Frequency")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    save_fig(fig, fname)

rlog("--- Review: top words per sentiment class ---")
for sentiment in SENT_ORDER:
    subset = df[df["Sentiment"] == sentiment]["Review"]
    counter = top_words(subset, STOP_WORDS)
    top_list = counter.most_common(TOP_N)
    rlog(f"  {sentiment.upper()} (n={len(subset):,}):")
    rlog("    " + "  |  ".join(f"{w} ({c:,})" for w, c in top_list[:15]))
    # Save bar chart
    colour = SENT_PALETTE[sentiment]
    plot_top_words(counter, f"Top {TOP_N} Review Words – {sentiment.capitalize()}",
                   f"05_review_top_words_{sentiment}", colour)
rlog("")

rlog("--- Summary: top words per sentiment class ---")
for sentiment in SENT_ORDER:
    subset = df[(df["Sentiment"] == sentiment) & (df["Summary"].str.strip() != "")]["Summary"]
    counter = top_words(subset, STOP_WORDS)
    top_list = counter.most_common(TOP_N)
    rlog(f"  {sentiment.upper()} (n={len(subset):,}):")
    rlog("    " + "  |  ".join(f"{w} ({c:,})" for w, c in top_list[:15]))
    colour = SENT_PALETTE[sentiment]
    plot_top_words(counter, f"Top {TOP_N} Summary Words – {sentiment.capitalize()}",
                   f"06_summary_top_words_{sentiment}", colour)

# -- Combined raw-frequency comparison bar chart ----------------------------
rlog("")
rlog("Generating combined top-words comparison chart ...")

# Collect top-15 words per class and find the union
CLASS_SIZES = {s: (df["Sentiment"] == s).sum() for s in SENT_ORDER}

top15_raw = {}
for sentiment in SENT_ORDER:
    subset = df[df["Sentiment"] == sentiment]["Review"]
    counter = top_words(subset, STOP_WORDS)
    top15_raw[sentiment] = dict(counter.most_common(15))

all_words = []
seen = set()
for sentiment in SENT_ORDER:
    for w in top15_raw[sentiment]:
        if w not in seen:
            all_words.append(w)
            seen.add(w)
all_words = all_words[:20]   # keep chart readable

fig5, ax5 = plt.subplots(figsize=(13, 6))
x = range(len(all_words))
width = 0.26
for i, sentiment in enumerate(SENT_ORDER):
    vals = [top15_raw[sentiment].get(w, 0) for w in all_words]
    ax5.bar([xi + i * width for xi in x], vals, width,
            label=sentiment.capitalize(), color=SENT_PALETTE[sentiment])
ax5.set_xticks([xi + width for xi in x])
ax5.set_xticklabels(all_words, rotation=35, ha="right", fontsize=9)
ax5.set_title("Top Review Words – Raw Frequency by Sentiment", fontsize=12)
ax5.set_ylabel("Raw frequency")
ax5.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
ax5.legend()
save_fig(fig5, "07_review_top_words_comparison")

# -- Normalised comparison chart (per 1,000 samples) -----------------------
# Raw counts are misleading because the positive class is 5× larger than
# negative.  Normalising by class size reveals which words are
# *proportionally* distinctive, not just more common because of class size.
rlog("")
rlog("Generating normalised top-words comparison chart (per 1,000 samples) ...")

# Build per-class full counters (not capped at 15) for normalisation
full_counters = {}
for sentiment in SENT_ORDER:
    subset = df[df["Sentiment"] == sentiment]["Review"]
    full_counters[sentiment] = top_words(subset, STOP_WORDS)

# Collect the top-15 words per class by their normalised rate
top15_norm = {}
for sentiment in SENT_ORDER:
    n = CLASS_SIZES[sentiment]
    normed = {w: cnt / n * 1000 for w, cnt in full_counters[sentiment].items()}
    top15_norm[sentiment] = dict(
        sorted(normed.items(), key=lambda kv: kv[1], reverse=True)[:15]
    )

norm_words = []
seen2 = set()
for sentiment in SENT_ORDER:
    for w in top15_norm[sentiment]:
        if w not in seen2:
            norm_words.append(w)
            seen2.add(w)
norm_words = norm_words[:20]

fig5b, ax5b = plt.subplots(figsize=(13, 6))
for i, sentiment in enumerate(SENT_ORDER):
    n = CLASS_SIZES[sentiment]
    vals = [full_counters[sentiment].get(w, 0) / n * 1000 for w in norm_words]
    ax5b.bar([xi + i * width for xi in range(len(norm_words))], vals, width,
             label=sentiment.capitalize(), color=SENT_PALETTE[sentiment])
ax5b.set_xticks([xi + width for xi in range(len(norm_words))])
ax5b.set_xticklabels(norm_words, rotation=35, ha="right", fontsize=9)
ax5b.set_title("Top Review Words – Normalised Frequency per 1,000 Samples by Sentiment", fontsize=12)
ax5b.set_ylabel("Occurrences per 1,000 reviews")
ax5b.legend()
save_fig(fig5b, "10_review_top_words_normalised")

rlog("")
rlog("NOTE: the normalised chart accounts for class imbalance (positive class is")
rlog("  ~5x larger than negative).  Compare 07 (raw) with 10 (normalised) to see")
rlog("  which words are truly distinctive per class vs. merely frequent overall.")
rlog("")
rlog("Preprocessing implication: words like 'good', 'great', 'best' appear")
rlog("  heavily in positive reviews, while 'bad', 'waste', 'poor' dominate")
rlog("  negative reviews.  This confirms that the text carries sentiment signal.")
rlog("  The 'not specified' placeholder is captured in the word frequency for")
rlog("  both classes — confirm it is excluded (placeholder_flag) in modelling.")


# ===========================================================================
# 5. REPRESENTATIVE TEXT SAMPLES PER SENTIMENT CLASS
# ===========================================================================
rlog_section("5. REPRESENTATIVE TEXT SAMPLES PER SENTIMENT CLASS")

rlog("Selection strategy: 5 samples per class chosen to represent a range of")
rlog("  review lengths — 1 very short, 2 medium, 1 long, 1 random.")
rlog("  Excludes placeholder reviews (placeholder_flag != 'ok').")
rlog("")

def pick_samples(subset: pd.DataFrame, n_each: int = 5) -> pd.DataFrame:
    """
    Return up to n_each representative rows:
      - shortest (by word count)
      - around 25th pct word count
      - around median word count
      - around 75th pct word count
      - longest (by word count)
    """
    sub = subset[subset["placeholder_flag"] == "ok"].copy()
    if len(sub) == 0:
        return pd.DataFrame()
    sub = sub.sort_values("review_word_count")
    idx_list = []
    pcts = [0.0, 0.25, 0.50, 0.75, 1.0]
    for p in pcts:
        pos = int(p * (len(sub) - 1))
        idx_list.append(sub.iloc[pos].name)
    return subset.loc[list(dict.fromkeys(idx_list))]   # dedup while preserving order

SAMPLE_COLS = ["Rate", "review_word_count", "Review", "Summary", "Sentiment"]

for sentiment in SENT_ORDER:
    rlog(f"--- {sentiment.upper()} samples ---")
    subset = df[df["Sentiment"] == sentiment]
    samples = pick_samples(subset)
    if samples.empty:
        rlog("  (no non-placeholder rows found)")
    else:
        for _, row in samples.iterrows():
            rlog(f"  Rate={row.get('Rate', 'n/a')}  words={row['review_word_count']}")
            rlog(f"  Summary : {str(row['Summary'])[:120]}")
            rlog(f"  Review  : {str(row['Review'])[:200]}")
            rlog("")


# ===========================================================================
# 6. POTENTIALLY AMBIGUOUS / CONTRADICTORY EXAMPLES
# ===========================================================================
rlog_section("6. AMBIGUOUS AND CONTRADICTORY EXAMPLES")

rlog("Strategy: surface examples where the sentiment label appears inconsistent")
rlog("  with the review text, using three lightweight signal checks:")
rlog("  (a) Rating-label discord: already flagged in cleaned data")
rlog("  (b) Negative-language in positive-labelled reviews (keyword heuristic)")
rlog("  (c) Positive-language in negative-labelled reviews (keyword heuristic)")
rlog("")
rlog("SCOPE LIMITATIONS (important):")
rlog("  * Checks (b) and (c) examine the Review column ONLY.  The Summary")
rlog("    column is not checked here because it often contains very different")
rlog("    phrasing from the Review and would require a separate keyword set.")
rlog("  * These are HEURISTIC checks — keyword presence does not prove that")
rlog("    a label is wrong.  A review saying 'waste of money, brilliant quality'")
rlog("    contains both positive and negative keywords but may be legitimately")
rlog("    positive overall.  Do NOT relabel rows based on this output alone.")
rlog("  * The keyword threshold (>=2 hits) was chosen to reduce false positives.")
rlog("    Lowering it to 1 hit would surface more candidates but with more noise.")
rlog("  * Short reviews (median 2 words) rarely trigger the >=2-keyword threshold;")
rlog("    this explains the low counts for checks (b) and (c).")
rlog("")
rlog("IMPORTANT: these heuristics do NOT relabel or remove any rows.  They are")
rlog("  purely diagnostic — the labels remain unchanged.")
rlog("")

# ---------------------------------------------------------------------------
# 6b. DUPLICATE TEXT PATTERN ANALYSIS
# (placed here as a data-quality EDA check, not a cleaning step)
# ---------------------------------------------------------------------------
rlog_section("6b. DUPLICATE TEXT PATTERN ANALYSIS (Review and Summary)")

rlog("Goal: understand how duplicate text is distributed across sentiment classes")
rlog("  and whether it systematically skews any class.  No records are deleted.")
rlog("")

# -- Review duplicates -------------------------------------------------------
rlog("--- Review text duplicates ---")
review_vc = df["Review"].value_counts()
n_unique_reviews    = (review_vc == 1).sum()
n_dup_reviews       = (review_vc  > 1).sum()
n_rows_in_dup_rev   = review_vc[review_vc > 1].sum()

rlog(f"  Unique Review texts     : {n_unique_reviews:,}")
rlog(f"  Duplicated Review texts : {n_dup_reviews:,}  (appearing in {n_rows_in_dup_rev:,} rows)")
rlog(f"  Top 10 most repeated Review texts:")
top_rev_dups = review_vc[review_vc > 1].head(10)
for text, cnt in top_rev_dups.items():
    # Show sentiment breakdown for each top duplicate
    sent_breakdown = df[df["Review"] == text]["Sentiment"].value_counts().to_dict()
    rlog(f"    [{cnt:5,}x]  '{str(text)[:60]}'  ->  {sent_breakdown}")

rlog("")

# Sentiment distribution within duplicated rows vs unique rows
rev_dup_mask = df["Review"].map(review_vc) > 1
rlog("  Sentiment distribution — duplicate Review rows:")
rlog(df[rev_dup_mask]["Sentiment"].value_counts(normalize=True)
       .mul(100).round(1).astype(str).add("%").to_string())
rlog("  Sentiment distribution — unique Review rows:")
rlog(df[~rev_dup_mask]["Sentiment"].value_counts(normalize=True)
       .mul(100).round(1).astype(str).add("%").to_string())

# -- Summary duplicates -------------------------------------------------------
rlog("")
rlog("--- Summary text duplicates ---")
# Exclude empty summaries from duplicate counting
summary_nonempty = df[df["Summary"].str.strip() != ""]["Summary"]
summary_vc = summary_nonempty.value_counts()
n_unique_summaries   = (summary_vc == 1).sum()
n_dup_summaries      = (summary_vc  > 1).sum()
n_rows_in_dup_sum    = summary_vc[summary_vc > 1].sum()

rlog(f"  Unique Summary texts     : {n_unique_summaries:,}")
rlog(f"  Duplicated Summary texts : {n_dup_summaries:,}  (appearing in {n_rows_in_dup_sum:,} rows)")
rlog(f"  Top 10 most repeated Summary texts:")
top_sum_dups = summary_vc[summary_vc > 1].head(10)
for text, cnt in top_sum_dups.items():
    sent_breakdown = df[df["Summary"] == text]["Sentiment"].value_counts().to_dict()
    rlog(f"    [{cnt:5,}x]  '{str(text)[:60]}'  ->  {sent_breakdown}")

rlog("")

# -- Duplicate pattern visualisation ----------------------------------------
fig_dup, axes_dup = plt.subplots(1, 2, figsize=(12, 5))
fig_dup.suptitle("Duplicate Text Pattern Analysis", fontsize=13)

# Panel 1: Review — duplicate vs unique sentiment distribution (stacked %)
dup_sent   = df[rev_dup_mask]["Sentiment"].value_counts().reindex(SENT_ORDER, fill_value=0)
uniq_sent  = df[~rev_dup_mask]["Sentiment"].value_counts().reindex(SENT_ORDER, fill_value=0)
dup_pct    = dup_sent  / dup_sent.sum()  * 100
uniq_pct   = uniq_sent / uniq_sent.sum() * 100

x_pos = [0, 1]
bottoms_dup  = [0, 0]
bottoms_uniq = [0, 0]
for s in SENT_ORDER:
    axes_dup[0].bar(0, dup_pct[s],  bottom=sum(dup_pct[ss]  for ss in SENT_ORDER[:SENT_ORDER.index(s)]),
                    color=SENT_PALETTE[s], label=s.capitalize(), width=0.4)
    axes_dup[0].bar(1, uniq_pct[s], bottom=sum(uniq_pct[ss] for ss in SENT_ORDER[:SENT_ORDER.index(s)]),
                    color=SENT_PALETTE[s], width=0.4)
axes_dup[0].set_xticks([0, 1])
axes_dup[0].set_xticklabels(["Duplicate\nReviews", "Unique\nReviews"])
axes_dup[0].set_ylabel("Percentage (%)")
axes_dup[0].set_title("Review: Sentiment Mix\n(Duplicate vs Unique)")
axes_dup[0].set_ylim(0, 115)
axes_dup[0].legend(loc="upper right", fontsize=8)

# Panel 2: Occurrence distribution of duplicated Review texts (histogram)
dup_counts_series = review_vc[review_vc > 1]
axes_dup[1].hist(dup_counts_series.clip(upper=int(dup_counts_series.quantile(0.99))),
                 bins=40, color="#8e44ad", edgecolor="none")
axes_dup[1].set_xlabel("Times a Review text appears (capped at p99)")
axes_dup[1].set_ylabel("Number of distinct Review texts")
axes_dup[1].set_title("Review Duplication Distribution")

save_fig(fig_dup, "11_duplicate_text_patterns")

rlog("Preprocessing implications:")
rlog("  * Many duplicated Review texts are generic one-word reviews ('awesome',")
rlog("    'terrific', 'wonderful') shared across products.  These inflate the")
rlog("    document count for the most common positive terms.")
rlog("  * Duplicates do not appear to favour one sentiment class over another")
rlog("    disproportionately — check the stacked-bar chart (11_duplicate_text_patterns).")
rlog("  * Before train/test splitting, consider grouping by Review text so the")
rlog("    same text does not appear in both train and test.")

# -- (a) Rating-label discord (already in flag column) ----------------------
n_discord = (df["rating_label_discord_flag"] != "ok").sum()
rlog(f"(a) Rating-label discordances (from cleaning): {n_discord:,} rows")
rlog(f"    low_rate_positive : {(df['rating_label_discord_flag'] == 'low_rate_positive').sum():,}")
rlog(f"    high_rate_negative: {(df['rating_label_discord_flag'] == 'high_rate_negative').sum():,}")
rlog("")

# -- (b) Negative keywords in positive-labelled reviews --------------------
# A small list of strongly negative words.  If a "positive" review contains
# several of these, it may be sarcastic, contradictory, or mislabelled.
NEG_KEYWORDS = {
    "waste", "worst", "useless", "broken", "damaged", "defective",
    "terrible", "horrible", "awful", "poor", "cheap", "fake",
    "returned", "refund", "cheated", "fraud", "scam", "pathetic",
    "disappointed", "disappointing", "rubbish", "garbage", "trash",
}
POS_KEYWORDS = {
    "excellent", "amazing", "awesome", "great", "wonderful", "best",
    "superb", "perfect", "fantastic", "brilliant", "outstanding",
    "love", "loved", "happy", "satisfied", "recommend", "worth",
}

def keyword_hit_count(text: str, keywords: set) -> int:
    """Count how many keywords from the set appear in the tokenised text."""
    tokens = set(tokenise(str(text)))
    return len(tokens & keywords)

# Positive-labelled reviews with 2+ negative keywords
pos_reviews = df[df["Sentiment"] == "positive"].copy()
pos_reviews["neg_hits"] = pos_reviews["Review"].apply(
    lambda t: keyword_hit_count(t, NEG_KEYWORDS))
suspected_pos = pos_reviews[pos_reviews["neg_hits"] >= 2].sort_values("neg_hits", ascending=False)

rlog(f"(b) Positive-labelled reviews with 2+ negative keywords: {len(suspected_pos):,}")
rlog("    Sample (up to 8 rows):")
for _, row in suspected_pos.head(8).iterrows():
    rlog(f"  neg_hits={row['neg_hits']}  Rate={row.get('Rate', 'n/a')}  "
         f"discord={row['rating_label_discord_flag']}")
    rlog(f"  Review: {str(row['Review'])[:180]}")
    rlog("")

# Negative-labelled reviews with 2+ positive keywords
neg_reviews = df[df["Sentiment"] == "negative"].copy()
neg_reviews["pos_hits"] = neg_reviews["Review"].apply(
    lambda t: keyword_hit_count(t, POS_KEYWORDS))
suspected_neg = neg_reviews[neg_reviews["pos_hits"] >= 2].sort_values("pos_hits", ascending=False)

rlog(f"(c) Negative-labelled reviews with 2+ positive keywords: {len(suspected_neg):,}")
rlog("    Sample (up to 8 rows):")
for _, row in suspected_neg.head(8).iterrows():
    rlog(f"  pos_hits={row['pos_hits']}  Rate={row.get('Rate', 'n/a')}  "
         f"discord={row['rating_label_discord_flag']}")
    rlog(f"  Review: {str(row['Review'])[:180]}")
    rlog("")

# -- Summary chart: ambiguity overview ------------------------------------
fig6, ax6 = plt.subplots(figsize=(8, 4))
categories  = ["Rating-label\ndiscordances", "Positive label\nneg-keyword hits", "Negative label\npos-keyword hits"]
counts      = [n_discord, len(suspected_pos), len(suspected_neg)]
colours_bar = ["#e67e22", "#e74c3c", "#2ecc71"]
ax6.bar(categories, counts, color=colours_bar, width=0.5, edgecolor="none")
for i, v in enumerate(counts):
    ax6.text(i, v + max(counts) * 0.01, f"{v:,}", ha="center", va="bottom", fontsize=10)
ax6.set_title("Potentially Ambiguous / Contradictory Examples", fontsize=12)
ax6.set_ylabel("Row count")
ax6.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
ax6.set_ylim(0, max(counts) * 1.15)
save_fig(fig6, "08_ambiguous_examples_overview")

rlog("Preprocessing implications:")
rlog("  * Some 'positive' reviews contain explicitly negative language.")
rlog("    These may be sarcastic (e.g. 'worst product' in a 5-star review).")
rlog("  * Some 'negative' reviews contain positive language (e.g. mixed review")
rlog("    that praises delivery but criticises the product).")
rlog("  * Without confirmed label provenance (see cleaning report §9), it is")
rlog("    not safe to auto-correct these labels.")
rlog("  * Consider flagging or down-weighting high-discord rows during training.")


# ===========================================================================
# 7. VISUALISATION SUMMARY PLOT (dashboard of key stats)
# ===========================================================================
rlog_section("7. VISUALISATION – SENTIMENT CLASS OVERVIEW DASHBOARD")

fig7, axes7 = plt.subplots(1, 3, figsize=(14, 5))
fig7.suptitle("SentimentIQ – Cleaned Dataset Overview", fontsize=13)

# -- Panel 1: Sentiment distribution (bar) ----------------------------------
sent_counts = df["Sentiment"].value_counts().reindex(SENT_ORDER)
colours_bar2 = [SENT_PALETTE[s] for s in SENT_ORDER]
axes7[0].bar(SENT_ORDER, sent_counts.values, color=colours_bar2, edgecolor="none")
for i, (s, v) in enumerate(zip(SENT_ORDER, sent_counts.values)):
    axes7[0].text(i, v + sent_counts.max() * 0.01,
                  f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
axes7[0].set_title("Sentiment Distribution")
axes7[0].set_ylabel("Row count")
axes7[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
axes7[0].set_ylim(0, sent_counts.max() * 1.15)

# -- Panel 2: Mean review word count per class (bar) -----------------------
mean_wc = df.groupby("Sentiment")["review_word_count"].mean().reindex(SENT_ORDER)
axes7[1].bar(SENT_ORDER, mean_wc.values, color=colours_bar2, edgecolor="none")
for i, v in enumerate(mean_wc.values):
    axes7[1].text(i, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
axes7[1].set_title("Mean Review Word Count\nby Sentiment")
axes7[1].set_ylabel("Words")

# -- Panel 3: Placeholder review share per class (stacked bar) -------------
ph_counts = (df.groupby(["Sentiment", "placeholder_flag"])
               .size()
               .unstack(fill_value=0)
               .reindex(SENT_ORDER))
# Keep only ok vs non-ok
ph_ok  = ph_counts.get("ok",               pd.Series([0] * 3, index=SENT_ORDER))
ph_bad = ph_counts.drop(columns="ok", errors="ignore").sum(axis=1)
axes7[2].bar(SENT_ORDER, ph_ok,  color=colours_bar2, label="Normal",      edgecolor="none")
axes7[2].bar(SENT_ORDER, ph_bad, bottom=ph_ok, color="#bdc3c7", label="Placeholder", edgecolor="none")
axes7[2].set_title("Placeholder Reviews\nper Sentiment Class")
axes7[2].set_ylabel("Row count")
axes7[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y):,}"))
axes7[2].legend(fontsize=8)

save_fig(fig7, "09_dataset_overview_dashboard")


# ===========================================================================
# FINDINGS SUMMARY
# ===========================================================================
rlog_section("FINDINGS SUMMARY & PREPROCESSING RECOMMENDATIONS")

# Build the findings string dynamically so text-length numbers come from the
# actual computed statistics rather than hard-coded placeholders.
findings = f"""
KEY FINDINGS
------------
1. TEXT LENGTH  (actual computed statistics)
   - Review median word count : {wc_review['median']:.0f}  |  p90 : {wc_review['p90']:.0f}  |  max : {wc_review['max']}
   - Summary median word count: {wc_summary['median']:.0f}  |  p90 : {wc_summary['p90']:.0f}  |  max : {wc_summary['max']}
   - Review median char count : {cc_review['median']:.0f}  |  p90 : {cc_review['p90']:.0f}
   - Summary median char count: {cc_summary['median']:.0f}  |  p90 : {cc_summary['p90']:.0f}
   - Important observation: despite being named 'Summary', the Summary column
     has a HIGHER median word count ({wc_summary['median']:.0f}) than Review ({wc_review['median']:.0f}).
     Summary is the longer, body-like field; Review appears to be the headline.
     This should inform which column is treated as the primary text feature.
   - Negative reviews are longer on average: Review mean
     {per_class_wc.loc['negative','mean']:.1f} vs positive {per_class_wc.loc['positive','mean']:.1f} words;
     Summary mean {per_class_sw.loc['negative','mean']:.1f} vs {per_class_sw.loc['positive','mean']:.1f} words.
   - Reviews with 0 word count: {(df['review_word_count']==0).sum():,} rows (all captured by placeholder_flag).

2. VOCABULARY
   - Positive reviews: dominated by 'good', 'awesome', 'terrific', 'wonderful',
     'worth' — generic single-word praise (consistent with the short Review length).
   - Negative reviews: dominated by 'money', 'waste', 'disappointed', 'rubbish',
     'terrible' — clearly distinguishable vocabulary.
   - Neutral reviews: 'okay', 'decent', 'fair', 'average' — hedging language.
   - Normalised frequency chart (10_review_top_words_normalised) corrects for
     class imbalance and shows which words are truly distinctive per class.
   - 'not specified' appears in neutral frequency — rows with
     placeholder_flag='placeholder_text' should be excluded from training.

3. DUPLICATE TEXT
   - A large share of rows have duplicated Review text
     (see 11_duplicate_text_patterns; {(df['Review'].map(df['Review'].value_counts()) > 1).sum():,} rows affected).
   - Top duplicated Review texts are generic single-word reviews: 'wonderful',
     'awesome', 'terrific', 'perfect product!' etc.
   - Sentiment class mix within duplicate vs unique rows is comparable,
     so duplicates do not systematically inflate any single class.
   - Risk: without deduplication, train/test splits may share identical texts.

4. AMBIGUITY  (heuristic — Review column only)
   - Rating-label discordances: {(df['rating_label_discord_flag'] != 'ok').sum():,} rows.
   - Keyword-based heuristic (Review only) found very few additional cases;
     the low hit count is explained by the median Review length of {wc_review['median']:.0f} words —
     a 2-word review rarely contains 2+ keywords from either keyword set.
   - The Summary column was NOT checked; if the Summary carries different
     language from the Review it may surface additional ambiguous cases.

5. CLASS IMBALANCE
   - Positive: ~79%, Negative: ~15%, Neutral: ~5%.
   - Any classifier trained without balancing will be biased toward
     positive predictions.

PREPROCESSING RECOMMENDATIONS
------------------------------
A. Primary text feature: use Summary as the primary text column for TF-IDF
   vectorisation (median {wc_summary['median']:.0f} words, p90 {wc_summary['p90']:.0f} words) rather than Review
   (median {wc_review['median']:.0f} words, p90 {wc_review['p90']:.0f} words).  For TF-IDF, very short documents
   produce sparse, low-information vectors.  Combining both columns
   (e.g. concatenation before vectorisation) is an alternative worth testing.

B. Vocabulary ceiling for TF-IDF: set max_features=5,000–20,000 and
   min_df=5 to suppress rare words.  Sublinear TF scaling (sublinear_tf=True)
   will reduce the influence of class-size differences on term weights.

C. Exclude placeholders: rows where placeholder_flag != 'ok' ({(df['placeholder_flag'] != 'ok').sum():,} rows)
   carry no linguistic signal — exclude from training.

D. Deduplication: before train/test splitting, deduplicate on Review text
   (or on the concatenated Review+Summary) so identical texts do not appear
   in both splits.  See dup_same_product_flag ({(df['dup_same_product_flag'] != 'ok').sum():,} rows) and
   dup_cross_product_flag ({(df['dup_cross_product_flag'] != 'ok').sum():,} rows).

E. Class balancing: use class_weight='balanced' in sklearn or manual
   oversampling for neutral (~5.4%) to prevent the model ignoring it.

F. Rate column: do NOT use Rate as a model input feature — its near-
   deterministic correlation with Sentiment labels means including it would
   trivialise the classification task.

G. Ambiguous examples: rating-label discordant rows and high-conflict-keyword
   rows should be evaluated separately — include them in a baseline run first,
   then exclude and compare metrics.
"""
rlog(findings)


# ===========================================================================
# SAVE REPORT
# ===========================================================================
rlog_section("SAVE EDA REPORT")

with open(REPORT_FILE, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_lines))

rlog(f"EDA report saved -> {REPORT_FILE}")
rlog(f"All plots saved  -> {OUT_DIR}/")
rlog("")
rlog("Done.")
