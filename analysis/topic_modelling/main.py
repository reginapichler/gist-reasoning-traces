"""Fit BERTopic using the immutable outputs from ``preprocessing.py``.

Run:
    python analysis/topic_modelling/main.py
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

# UMAP needs a writable Numba cache.
_NUMBA_CACHE = (
    Path(__file__).resolve().parent
    / "data_preprocessed"
    / "cache"
    / "numba"
)
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(
        Path(__file__).resolve().parent
        / "data_preprocessed"
        / "cache"
        / "matplotlib"
    ),
)

import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
)
from umap import UMAP

import config as cfg


ILLEGAL_EXCEL_CHARACTERS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f]"
)


def excel_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove characters and excess text unsupported by Excel."""
    frame = frame.copy()
    for column in frame.select_dtypes(include=["object", "string"]):
        frame[column] = frame[column].map(
            lambda value: (
                ILLEGAL_EXCEL_CHARACTERS.sub("", value)[:32767]
                if isinstance(value, str)
                else value
            )
        )
    return frame


def keyword_stop_words() -> list[str]:
    """Keep negations while removing generic and configured discourse words."""
    negations = {"no", "not", "nor", "never"}
    return sorted(
        (set(ENGLISH_STOP_WORDS) - negations) | set(cfg.DOMAIN_STOP_WORDS)
    )


def load_preprocessed() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    data_dir = cfg.DATA_PREPROCESSED_DIR
    occurrences = pd.read_parquet(
        data_dir / "document_occurrences.parquet"
    )
    documents = pd.read_parquet(data_dir / "documents.parquet")
    embeddings = np.load(data_dir / "document_embeddings.npy")
    if len(documents) != len(embeddings):
        raise ValueError(
            "documents.parquet and document_embeddings.npy are not aligned."
        )
    if not np.array_equal(
        documents["document_id"].to_numpy(), np.arange(len(documents))
    ):
        raise ValueError("document_id order changed; rerun preprocessing.py.")
    return occurrences, documents, embeddings


def build_model() -> BERTopic:
    """Construct a reproducible BERTopic model."""
    if cfg.CLUSTERING_METHOD == "kmeans":
        clusterer = KMeans(
            n_clusters=cfg.N_TOPICS,
            random_state=cfg.SEED,
            n_init=cfg.KMEANS_N_INIT,
        )
    elif cfg.CLUSTERING_METHOD == "hdbscan":
        clusterer = HDBSCAN(
            min_cluster_size=cfg.HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=cfg.HDBSCAN_MIN_SAMPLES,
            metric="euclidean",
            cluster_selection_method="eom",
            core_dist_n_jobs=1,
        )
    else:
        raise ValueError("CLUSTERING_METHOD must be 'kmeans' or 'hdbscan'.")

    vectorizer = CountVectorizer(
        stop_words=keyword_stop_words(),
        ngram_range=cfg.NGRAM_RANGE,
        min_df=cfg.MIN_DF,
        max_df=cfg.MAX_DF,
        # The sklearn default keeps terms such as 2023 and CO2.
    )
    return BERTopic(
        embedding_model=SentenceTransformer(
            cfg.EMBED_MODEL, local_files_only=True
        ),
        umap_model=UMAP(
            n_neighbors=cfg.UMAP_N_NEIGHBORS,
            n_components=cfg.UMAP_N_COMPONENTS,
            min_dist=cfg.UMAP_MIN_DIST,
            metric="cosine",
            random_state=cfg.SEED,
        ),
        hdbscan_model=clusterer,
        vectorizer_model=vectorizer,
        representation_model=KeyBERTInspired(),
        calculate_probabilities=False,
        verbose=True,
    )


def attach_topics_to_occurrences(
    occurrences: pd.DataFrame,
    documents: pd.DataFrame,
    topics: list[int] | np.ndarray,
) -> pd.DataFrame:
    """Map unique-document topics back to every occurrence."""
    assignments = documents[["document_id"]].copy()
    assignments["topic"] = np.asarray(topics, dtype=int)
    out = occurrences.merge(
        assignments,
        on="document_id",
        how="left",
        validate="many_to_one",
    )
    out["included_in_model"] = out["topic"].notna()
    out["topic"] = out["topic"].astype("Int64")
    return out


def main() -> None:
    occurrences, documents, embeddings = load_preprocessed()

    model = build_model()
    topics, _ = model.fit_transform(
        documents["text"].tolist(), embeddings
    )
    document_topics = attach_topics_to_occurrences(
        occurrences, documents, topics
    )

    topic_info = model.get_topic_info().copy()
    topic_info["Keywords"] = topic_info["Representation"].map(
        lambda words: ", ".join(words[:10])
    )

    run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = cfg.RESULTS_DIR / run_id
    out.mkdir(parents=True)
    document_topics.to_parquet(
        out / "document_topics.parquet", index=False
    )
    topic_info.to_csv(out / "topic_info.csv", index=False)
    if cfg.SAVE_EXCEL:
        with pd.ExcelWriter(
            out / cfg.SAVE_EXCEL_NAME, engine="openpyxl"
        ) as writer:
            excel_safe(topic_info).to_excel(
                writer, sheet_name="topics", index=False
            )
            excel_safe(document_topics).to_excel(
                writer, sheet_name="documents", index=False
            )

    preprocessing = json.loads(
        (cfg.DATA_PREPROCESSED_DIR / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    run_info = {
        "run_id": run_id,
        "preprocessing": preprocessing,
        "topic_model": {
            "model": "BERTopic",
            "embedding_model": cfg.EMBED_MODEL,
            "clustering": {
                "method": cfg.CLUSTERING_METHOD,
                "n_topics": (
                    cfg.N_TOPICS
                    if cfg.CLUSTERING_METHOD == "kmeans"
                    else None
                ),
                "kmeans_n_init": cfg.KMEANS_N_INIT,
                "hdbscan_min_cluster_size": cfg.HDBSCAN_MIN_CLUSTER_SIZE,
                "hdbscan_min_samples": cfg.HDBSCAN_MIN_SAMPLES,
            },
            "umap": {
                "n_neighbors": cfg.UMAP_N_NEIGHBORS,
                "n_components": cfg.UMAP_N_COMPONENTS,
                "min_dist": cfg.UMAP_MIN_DIST,
                "metric": "cosine",
            },
            "ngram_range": cfg.NGRAM_RANGE,
            "min_df": cfg.MIN_DF,
            "max_df": cfg.MAX_DF,
            "domain_stop_words": sorted(cfg.DOMAIN_STOP_WORDS),
            "seed": cfg.SEED,
        },
        "data": {
            "model_documents": len(documents),
            "document_occurrences": len(occurrences),
        },
    }
    (out / "run_info.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf-8"
    )
    (cfg.RESULTS_DIR / "latest_run.txt").write_text(
        run_id + "\n", encoding="utf-8"
    )
    print(f"Saved topic assignments and topic info to {out}")


if __name__ == "__main__":
    main()
