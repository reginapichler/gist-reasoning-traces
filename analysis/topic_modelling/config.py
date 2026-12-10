"""Configuration shared by the topic-modelling pipeline."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TOPIC_DIR = Path(__file__).resolve().parent
ROOT = TOPIC_DIR.parents[1]
OUT = ROOT / "output"
DATA_PREPROCESSED_DIR = TOPIC_DIR / "data_preprocessed"
RESULTS_DIR = TOPIC_DIR / "results"

# ---------------------------------------------------------------------------
# Which model runs to load (label → folder under output/)
# ---------------------------------------------------------------------------
DEEPSEEK = "DeepSeek-V4-Flash-0731"
RUN_DIRS = {
    "gpt-oss low": OUT / "gpt-oss-120b_low" / "1ebb0c8dc26d4681bda9555908104e67",
    "gpt-oss medium": OUT / "gpt-oss-120b_medium" / "8b438992f14c4b6da28ec581572dcc85",
    "gpt-oss high": OUT / "gpt-oss-120b_high" / "10d7970dd8304f8cb06d174a851f8e2a",
    "DeepSeek high": OUT / f"{DEEPSEEK}_high" / "2c50bb4fcde3462f9d6cbe6516b686c9",
    "DeepSeek max": OUT / f"{DEEPSEEK}_max" / "4c3229ed86dc4fe6b1ef4b95c64ca68d",
}
KEEP_RUNS = list(RUN_DIRS)

# ---------------------------------------------------------------------------
# Topic model
# ---------------------------------------------------------------------------
N_TOPICS = 10
EMBED_MODEL = "all-MiniLM-L6-v2"
SEED = 42

# Prompt-copy similarity threshold.
THRESHOLD_PROMPT_COPY = 0.85
PROMPT_EXCERPT_MARKER = "Here is the excerpt"

# Document unit. Use 1 and 0 for sentence-level modelling.
SENTENCES_PER_DOCUMENT = 3
SENTENCE_OVERLAP = 1

# BERTopic
CLUSTERING_METHOD = "hdbscan"
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0
KMEANS_N_INIT = 10
HDBSCAN_MIN_CLUSTER_SIZE = 650
HDBSCAN_MIN_SAMPLES = 15

# Keyword representation. These settings affect topic labels, not embeddings.
NGRAM_RANGE = (1, 2)
MIN_DF = 5
MAX_DF = 0.85

# Add only corpus-specific discourse fillers after inspecting
# data_preprocessed/token_frequencies.csv. Do not add domain concepts such as
# "scope", "emissions", "value", "unit", or "year" without validation.
DOMAIN_STOP_WORDS = {
    "okay",
    "let",
    "lets",
}

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
SAVE_EXCEL = True
SAVE_EXCEL_NAME = "document_topics.xlsx"
SAVE_PLOTS = True
