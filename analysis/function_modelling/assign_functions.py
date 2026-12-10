"""Pilot: assign functional segments to one trace per model configuration."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import litellm
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
ANNOTATOR_MODEL = "gpt-6-luna"

RUN_DIRS = {
    "gpt-oss low": ROOT / "output/gpt-oss-120b_low/1ebb0c8dc26d4681bda9555908104e67",
    "gpt-oss medium": ROOT / "output/gpt-oss-120b_medium/8b438992f14c4b6da28ec581572dcc85",
    "gpt-oss high": ROOT / "output/gpt-oss-120b_high/10d7970dd8304f8cb06d174a851f8e2a",
    "DeepSeek high": ROOT / "output/DeepSeek-V4-Flash-0731_high/2c50bb4fcde3462f9d6cbe6516b686c9",
    "DeepSeek max": ROOT / "output/DeepSeek-V4-Flash-0731_max/4c3229ed86dc4fe6b1ef4b95c64ca68d",
}

CATEGORIES = {
    "TASK_ORIENTATION": "Restates or clarifies the task, rules, or output schema.",
    "PLANNING_SEARCH": "Plans the next search or analysis action.",
    "EVIDENCE_OBSERVATION": "States information found on the report page.",
    "INTERPRETATION_MAPPING": "Maps evidence to a scope, year, value, unit, or boundary.",
    "ELIGIBILITY_DECISION": "Decides whether a value should be included or excluded.",
    "VERIFICATION_REVISION": "Checks, confirms, or revises an earlier interpretation.",
    "ANSWER_CONSTRUCTION": "Actually writes or formats the final answer, such as JSON.",
    "ARTIFACT_NOISE": "Contains corrupted text or no meaningful reasoning step.",
}

SYSTEM_PROMPT = f"""You annotate reasoning traces from an information-extraction task.

Divide the trace into contiguous functional segments and assign exactly one
function to every segment.

Functions:
{chr(10).join(f"- {name}: {definition}" for name, definition in CATEGORIES.items())}

Rules:
- A segment may be part of a sentence, one sentence, or multiple sentences.
- Every segment must be functionally homogeneous.
- Start a new segment whenever the function changes, including within a sentence.
- Do not label an entire trace as ANSWER_CONSTRUCTION merely because it discusses
  the expected output. Task statements, evidence, interpretation, and decisions
  keep their own functions. ANSWER_CONSTRUCTION applies only when the answer is
  actually written or finalized.
- Copy the complete text of every segment exactly from the trace.
- Do not omit, rewrite, reorder, overlap, or duplicate text.
- Segments must cover the complete trace in order without gaps or overlaps.
- Before returning, verify that all segment texts concatenated reproduce the
  original trace exactly.
- Classify what a segment does, not whether it is correct.
- Return JSON only:
{{"segments": [{{"text": "complete exact segment text",
"function": "FUNCTION"}}]}}
"""


def load_representative_traces(run_dir: Path, count: int) -> list[dict]:
    """Sample traces deterministically across the trace-length distribution."""
    records = []
    for path in sorted((run_dir / "reasoning_traces").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for call_index, line in enumerate(handle):
                record = json.loads(line)
                text = record.get("reasoning_content")
                if text and text.strip() and not record.get("error"):
                    record["call_index"] = call_index
                    records.append(record)
    if not records:
        raise ValueError(f"No non-empty traces in {run_dir}")
    records.sort(key=lambda record: (len(record["reasoning_content"]), record["pdf"]))
    if count >= len(records):
        return records
    indices = [
        min(int((index + 0.5) * len(records) / count), len(records) - 1)
        for index in range(count)
    ]
    return [records[index] for index in indices]


def response_cost(response) -> float:
    """Read the USD cost reported by the LiteLLM gateway."""
    hidden = getattr(response, "_hidden_params", None) or {}
    headers = hidden.get("additional_headers") or {}
    return float(
        headers.get("llm_provider-x-litellm-response-cost")
        or hidden.get("response_cost")
        or 0
    )


def parse_annotation(content: str) -> dict:
    """Parse JSON, accepting an optional Markdown fence."""
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    return json.loads(fenced.group(1) if fenced else text)


def process_annotation(trace: str, annotation: dict) -> tuple[list[dict], str]:
    """Validate and retain complete segment texts returned by the model."""
    segments = annotation.get("segments")
    if not isinstance(segments, list) or not segments:
        return [], "Missing segments"
    if any(segment.get("function") not in CATEGORIES for segment in segments):
        return [], "Unknown function"
    for segment in segments:
        if not isinstance(segment.get("text"), str) or not segment["text"]:
            return [], "Missing segment text"
    processed = [
        {"text": segment["text"], "function": segment["function"]}
        for segment in segments
    ]
    if "".join(segment["text"] for segment in processed) != trace:
        return processed, "Segment texts do not reconstruct the trace exactly"
    return processed, ""


def annotate(trace: str) -> tuple[str, dict]:
    """Send one trace to Luna and return its raw response plus call metadata."""
    started = time.perf_counter()
    response = litellm.completion(
        model=f"litellm_proxy/{ANNOTATOR_MODEL}",
        api_base=os.environ["LITELLM_GATEWAY_API_BASE"].rstrip("/"),
        api_key=os.environ["LITELLM_GATEWAY_API_KEY"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": trace},
        ],
        temperature=0,
        reasoning_effort="none",
        extra_body={"drop_params": True},
        num_retries=3,
        timeout=180,
    )
    content = response.choices[0].message.content
    usage = response.usage
    metadata = {
        "annotator_model": ANNOTATOR_MODEL,
        "duration_seconds": round(time.perf_counter() - started, 3),
        "cost_usd": response_cost(response),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }
    return content, metadata


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Select traces without API calls.")
    parser.add_argument(
        "--traces-per-run",
        type=int,
        default=1,
        help="Number of traces sampled per model configuration (default: 1).",
    )
    args = parser.parse_args()
    if args.traces_per_run < 1:
        parser.error("--traces-per-run must be at least 1")

    selected = {
        name: load_representative_traces(path, args.traces_per_run)
        for name, path in RUN_DIRS.items()
    }
    if args.dry_run:
        for name, records in selected.items():
            lengths = ", ".join(
                f"{len(record['reasoning_content']):,}" for record in records
            )
            print(f"{name}: {len(records)} traces; characters: {lengths}")
        return

    load_dotenv(ROOT / ".env")
    for variable in ("LITELLM_GATEWAY_API_BASE", "LITELLM_GATEWAY_API_KEY"):
        if not os.getenv(variable):
            raise RuntimeError(f"Set {variable} in .env or the environment")

    output = RESULTS / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output.mkdir(parents=True)
    overview = []
    jobs = [
        (run, sample_index, record)
        for run, records in selected.items()
        for sample_index, record in enumerate(records, start=1)
    ]

    print(f"Saving results to {output}", flush=True)
    for index, (run, sample_index, record) in enumerate(jobs, start=1):
        trace = record["reasoning_content"]
        print(
            f"[{index}/{len(jobs)}] Annotating {run} #{sample_index} "
            f"({len(trace):,} characters)...",
            flush=True,
        )
        raw_response, metadata = annotate(trace)
        source = {
            "run": run,
            "sample_index": sample_index,
            "pdf": record["pdf"],
            "page_label": record.get("page_label"),
            "call_index": record["call_index"],
            "trace": trace,
        }
        try:
            annotation = parse_annotation(raw_response)
            segments, error = process_annotation(trace, annotation)
        except (json.JSONDecodeError, TypeError, AttributeError) as exception:
            annotation, segments, error = {}, [], f"Invalid JSON: {exception}"
        valid = not error
        print(
            f"    done in {metadata['duration_seconds']:.1f}s, "
            f"${metadata['cost_usd']:.6f}, valid={valid}",
            flush=True,
        )
        result = {
            "source": source,
            "segments": segments,
            "validation": {"valid": valid, "error": error or None},
            "request": metadata,
        }
        if not annotation:
            result["raw_response"] = raw_response
        run_dir = output / slug(run)
        run_dir.mkdir(exist_ok=True)
        (run_dir / f"{sample_index:03d}_annotation.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        counts = {
            category: sum(
                segment["function"] == category
                for segment in segments
            )
            for category in CATEGORIES
        }
        overview.append({
            "run": run,
            "sample_index": sample_index,
            "pdf": record["pdf"],
            "trace_chars": len(trace),
            "segments": len(segments),
            "valid": valid,
            **{key: metadata[key] for key in (
                "duration_seconds", "cost_usd", "prompt_tokens", "completion_tokens"
            )},
            **counts,
        })

    with (output / "overview.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=overview[0])
        writer.writeheader()
        writer.writerows(overview)
    (output / "overview.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(overview)} annotations to {output}")
    print(f"Total cost: ${sum(row['cost_usd'] for row in overview):.6f}")


if __name__ == "__main__":
    main()
