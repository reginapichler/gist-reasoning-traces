"""Analyze saved BERTopic results without refitting the model.

Run:
    python analysis/topic_modelling/analysis.py
"""

from __future__ import annotations

import os
from pathlib import Path

_MATPLOTLIB_CACHE = (
    Path(__file__).resolve().parent
    / "data_preprocessed"
    / "cache"
    / "matplotlib"
)
_MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MATPLOTLIB_CACHE))

import matplotlib.pyplot as plt
import pandas as pd

import config as cfg


def build_topic_summary(
    documents: pd.DataFrame, topic_info: pd.DataFrame
) -> pd.DataFrame:
    included = documents.loc[documents["included_in_model"]].copy()
    counts = (
        included.groupby("topic")
        .agg(
            document_occurrences=("text", "size"),
            unique_documents=("document_id", "nunique"),
            traces=("trace_id", "nunique"),
        )
        .reset_index()
    )
    counts["corpus_share"] = (
        counts["document_occurrences"]
        / counts["document_occurrences"].sum()
    )
    info = topic_info.rename(columns={"Topic": "topic"})
    return counts.merge(info, on="topic", how="left").sort_values(
        "document_occurrences", ascending=False
    )


def build_topic_mix(documents: pd.DataFrame) -> pd.DataFrame:
    included = documents.loc[documents["included_in_model"]]
    counts = (
        included.groupby(["run", "topic"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    counts["share"] = counts["count"] / counts.groupby("run")[
        "count"
    ].transform("sum")
    return counts


def save_topic_mix_plot(mix: pd.DataFrame, results: Path) -> None:
    top_topics = (
        mix.loc[mix["topic"] != -1]
        .groupby("topic")["count"]
        .sum()
        .nlargest(10)
        .index.tolist()
    )
    plot_mix = mix.copy()
    plot_mix["topic_label"] = plot_mix["topic"].map(
        lambda topic: (
            "Unassigned"
            if topic == -1
            else f"T{topic}"
            if topic in top_topics
            else "Other assigned"
        )
    )
    plot_data = (
        plot_mix.groupby(["run", "topic_label"], observed=True)["share"]
        .sum()
        .unstack(fill_value=0)
        .fillna(0)
        .reindex(cfg.KEEP_RUNS)
    )
    ax = plot_data.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 5),
        colormap="tab10",
    )
    ax.set_xlabel("")
    ax.set_ylabel("Share of document occurrences")
    ax.set_title("Topic mix by model and reasoning effort")
    ax.legend(
        title="Topic",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    figure = ax.get_figure()
    figure.tight_layout()
    figure.savefig(
        results / "topic_mix_by_run.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def representative_documents(
    documents: pd.DataFrame, n: int = 5
) -> pd.DataFrame:
    """Return frequent, auditable examples (not centroid-nearest claims)."""
    included = documents.loc[documents["included_in_model"]]
    examples = (
        included.groupby(["topic", "document_id", "text"], as_index=False)
        .size()
        .rename(columns={"size": "occurrences"})
        .sort_values(
            ["topic", "occurrences"],
            ascending=[True, False],
        )
    )
    return examples.groupby("topic", as_index=False).head(n)


def main() -> None:
    run_id = (cfg.RESULTS_DIR / "latest_run.txt").read_text(
        encoding="utf-8"
    ).strip()
    results = cfg.RESULTS_DIR / run_id
    documents = pd.read_parquet(results / "document_topics.parquet")
    sentences = pd.read_parquet(
        cfg.DATA_PREPROCESSED_DIR / "sentences.parquet"
    )
    topic_info = pd.read_csv(results / "topic_info.csv")

    summary = build_topic_summary(documents, topic_info)
    mix = build_topic_mix(documents)
    examples = representative_documents(documents)
    prompt_copy = (
        sentences.groupby("run", observed=True)
        .agg(
            sentence_occurrences=("text", "size"),
            prompt_copy_share=("prompt_copy", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(results / "topic_summary.csv", index=False)
    mix.to_csv(results / "topic_mix_by_run.csv", index=False)
    examples.to_csv(
        results / "representative_documents.csv", index=False
    )
    prompt_copy.to_csv(
        results / "prompt_copy_summary.csv", index=False
    )
    if cfg.SAVE_PLOTS:
        save_topic_mix_plot(mix, results)
    print(f"Saved analysis tables and plots to {results}")


if __name__ == "__main__":
    main()
