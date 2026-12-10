"""Prepare reasoning sentences for BERTopic.

The saved ``text`` is lightly normalized but not lowercased, stemmed, or stripped
of numbers. Transformer embeddings benefit from the original linguistic context.
Stop-word removal is performed later and only for topic-keyword extraction.

Run from the repository root:
    python analysis/topic_modelling/preprocessing.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from syntok.segmenter import process

import config as cfg


WORD = re.compile(r"(?u)\b\w+\b")


def normalize_text(text: str) -> str:
    """Apply conservative Unicode and whitespace normalization."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def comparison_key(text: str) -> str:
    """Normalize text for exact comparison."""
    return re.sub(r"\s+", " ", normalize_text(text)).strip().casefold()


def split_sentences(text: str) -> list[str]:
    """Segment text without changing case, punctuation, or numbers."""
    sentences: list[str] = []
    for paragraph in process(normalize_text(text)):
        for tokens in paragraph:
            candidate = "".join(
                token.spacing + token.value for token in tokens
            )
            sentence = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s+", "", candidate)
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if sentence:
                sentences.append(sentence)
    return sentences


def load_reasoning_sentences() -> tuple[pd.DataFrame, list[str]]:
    """Load one row per sentence occurrence and all prompt instructions."""
    rows: list[dict] = []
    instruction_by_key: dict[str, str] = {}
    trace_id = 0

    for run, run_dir in cfg.RUN_DIRS.items():
        trace_dir = run_dir / "reasoning_traces"
        if not trace_dir.is_dir():
            raise FileNotFoundError(f"Missing reasoning traces: {trace_dir}")

        for path in sorted(trace_dir.glob("*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for call_index, line in enumerate(handle):
                    call = json.loads(line)
                    reasoning = call.get("reasoning_content")
                    if not reasoning or not str(reasoning).strip():
                        continue

                    prompt = call.get("prompt")
                    if isinstance(prompt, str):
                        instruction_text = prompt.split(
                            cfg.PROMPT_EXCERPT_MARKER, 1
                        )[0]
                        for instruction in split_sentences(instruction_text):
                            instruction_by_key.setdefault(
                                comparison_key(instruction), instruction
                            )

                    report = Path(
                        str(call.get("pdf", "")).replace("\\", "/")
                    ).name
                    for position, sentence in enumerate(
                        split_sentences(str(reasoning))
                    ):
                        rows.append(
                            {
                                "trace_id": trace_id,
                                "run": run,
                                "report": report,
                                "call_index": call_index,
                                "sentence_pos": position,
                                "text": sentence,
                            }
                        )
                    trace_id += 1

    if not rows:
        raise ValueError("No reasoning sentences were loaded.")
    return pd.DataFrame(rows), list(instruction_by_key.values())


def embed_unique_sentences(
    unique_sentences: pd.DataFrame,
    instructions: list[str],
) -> tuple[SentenceTransformer, np.ndarray, np.ndarray]:
    """Embed model documents and prompt instructions with the same model."""
    model = SentenceTransformer(cfg.EMBED_MODEL)
    embeddings = model.encode(
        unique_sentences["text"].tolist(),
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    instruction_embeddings = model.encode(
        instructions,
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return model, np.asarray(embeddings), np.asarray(instruction_embeddings)


def mark_prompt_copies(
    unique_sentences: pd.DataFrame,
    embeddings: np.ndarray,
    instructions: list[str],
    instruction_embeddings: np.ndarray,
) -> pd.DataFrame:
    """Mark sentences that are semantically close to prompt instructions."""
    out = unique_sentences.copy()
    similarities = embeddings @ instruction_embeddings.T
    closest = similarities.argmax(axis=1)
    out["prompt_similarity"] = similarities.max(axis=1)
    out["prompt_instruction"] = [instructions[i] for i in closest]
    out["prompt_copy"] = (
        out["prompt_similarity"] >= cfg.THRESHOLD_PROMPT_COPY
    )
    return out


def build_document_occurrences(
    sentences: pd.DataFrame,
) -> pd.DataFrame:
    """Combine consecutive non-prompt sentences within each trace."""
    size = cfg.SENTENCES_PER_DOCUMENT
    overlap = cfg.SENTENCE_OVERLAP
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError(
            "Require SENTENCES_PER_DOCUMENT >= 1 and "
            "0 <= SENTENCE_OVERLAP < SENTENCES_PER_DOCUMENT."
        )

    rows = []
    stride = size - overlap
    clean = sentences.loc[~sentences["prompt_copy"]]
    for trace_id, trace in clean.groupby("trace_id", sort=False):
        trace = trace.sort_values("sentence_pos")
        for start in range(0, len(trace), stride):
            if start > 0 and len(trace) - start <= overlap:
                break
            window = trace.iloc[start : start + size]
            rows.append(
                {
                    "trace_id": trace_id,
                    "run": window["run"].iloc[0],
                    "report": window["report"].iloc[0],
                    "start_position": int(window["sentence_pos"].iloc[0]),
                    "end_position": int(window["sentence_pos"].iloc[-1]),
                    "n_sentences": len(window),
                    "text": " ".join(window["text"]),
                    "sentence_ids": window["sentence_id"].tolist(),
                }
            )
    return pd.DataFrame(rows)


def token_frequency(sentences: pd.Series) -> pd.DataFrame:
    """Create an audit table; this does not alter model input."""
    counts = Counter(
        token.casefold()
        for text in sentences
        for token in WORD.findall(text)
    )
    return pd.DataFrame(
        counts.most_common(), columns=["token", "count"]
    )


def audit_sample(occurrences: pd.DataFrame) -> pd.DataFrame:
    """Provide random and boundary cases for manual segmentation review."""
    audit = occurrences.copy()
    audit["character_count"] = audit["text"].str.len()
    random = audit.sample(
        n=min(300, len(audit)), random_state=cfg.SEED
    ).assign(audit_reason="random")
    shortest = audit.nsmallest(
        min(100, len(audit)), "character_count"
    ).assign(audit_reason="shortest")
    longest = audit.nlargest(
        min(100, len(audit)), "character_count"
    ).assign(audit_reason="longest")
    return pd.concat(
        [random, shortest, longest], ignore_index=True
    ).drop_duplicates(["trace_id", "sentence_pos", "audit_reason"])


def main() -> None:
    cfg.DATA_PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    occurrences, instructions = load_reasoning_sentences()
    unique = occurrences[["text"]].drop_duplicates().reset_index(drop=True)
    unique.insert(0, "sentence_id", np.arange(len(unique)))
    occurrence_counts = occurrences["text"].value_counts()
    unique["occurrence_count"] = unique["text"].map(occurrence_counts)

    model, embeddings, instruction_embeddings = embed_unique_sentences(
        unique, instructions
    )
    unique = mark_prompt_copies(
        unique, embeddings, instructions, instruction_embeddings
    )
    occurrences = occurrences.merge(
        unique[
            [
                "sentence_id",
                "text",
                "occurrence_count",
                "prompt_similarity",
                "prompt_instruction",
                "prompt_copy",
            ]
        ],
        on="text",
        how="left",
        validate="many_to_one",
    )

    document_occurrences = build_document_occurrences(occurrences)
    documents = (
        document_occurrences[["text"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    documents.insert(0, "document_id", np.arange(len(documents)))
    document_counts = document_occurrences["text"].value_counts()
    documents["occurrence_count"] = documents["text"].map(document_counts)
    document_occurrences = document_occurrences.merge(
        documents, on="text", how="left", validate="many_to_one"
    )
    document_embeddings = model.encode(
        documents["text"].tolist(),
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    out = cfg.DATA_PREPROCESSED_DIR
    occurrences.to_parquet(out / "sentences.parquet", index=False)
    unique.to_parquet(out / "unique_sentences.parquet", index=False)
    document_occurrences.to_parquet(
        out / "document_occurrences.parquet", index=False
    )
    documents.to_parquet(out / "documents.parquet", index=False)
    pd.DataFrame({"instruction": instructions}).to_parquet(
        out / "instructions.parquet", index=False
    )
    np.save(out / "embeddings.npy", embeddings)
    np.save(out / "document_embeddings.npy", document_embeddings)
    token_frequency(occurrences["text"]).to_csv(
        out / "token_frequencies.csv", index=False
    )
    audit_sample(occurrences).to_csv(
        out / "preprocessing_audit_sample.csv", index=False
    )

    metadata = {
        "embedding_model": cfg.EMBED_MODEL,
        "n_occurrences": len(occurrences),
        "n_unique_sentences": len(unique),
        "n_document_occurrences": len(document_occurrences),
        "n_unique_documents": len(documents),
        "n_traces": int(occurrences["trace_id"].nunique()),
        "n_instructions": len(instructions),
        "prompt_copy_threshold": cfg.THRESHOLD_PROMPT_COPY,
        "prompt_copy_occurrences": int(occurrences["prompt_copy"].sum()),
        "preprocessing": {
            "sentence_segmenter": "syntok",
            "unicode_normalization": "NFKC",
            "lowercase_model_text": False,
            "stemming": False,
            "lemmatization": False,
            "numbers_removed": False,
            "short_fragments_removed": False,
            "stopwords_removed_from_embeddings": False,
            "sentences_per_document": cfg.SENTENCES_PER_DOCUMENT,
            "sentence_overlap": cfg.SENTENCE_OVERLAP,
        },
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Saved {len(occurrences):,} sentence occurrences "
        f"and {len(document_occurrences):,} document occurrences "
        f"to {out}"
    )


if __name__ == "__main__":
    main()
