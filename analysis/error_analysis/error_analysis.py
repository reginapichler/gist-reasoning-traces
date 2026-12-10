"""Compare reasoning levels per page and save both traces in one CSV."""

from __future__ import annotations

import json
import pickle
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "output"
EXCLUDED_REPORTS = {"everi holdings_2019_report.pdf"}

DS = "DeepSeek-V4-Flash-0731"
RUNS = {
    "gpt-oss low": {
        "model": "gpt-oss-120b",
        "effort": "low",
        "dir": ROOT / "output/gpt-oss-120b_low/1ebb0c8dc26d4681bda9555908104e67",
    },
    "gpt-oss medium": {
        "model": "gpt-oss-120b",
        "effort": "medium",
        "dir": ROOT / "output/gpt-oss-120b_medium/8b438992f14c4b6da28ec581572dcc85",
    },
    "gpt-oss high": {
        "model": "gpt-oss-120b",
        "effort": "high",
        "dir": ROOT / "output/gpt-oss-120b_high/10d7970dd8304f8cb06d174a851f8e2a",
    },
    "DeepSeek none": {
        "model": DS,
        "effort": "none",
        "dir": ROOT / f"output/{DS}_none/36d2ec86e72a46c2add18310d90ea4db",
    },
    "DeepSeek high": {
        "model": DS,
        "effort": "high",
        "dir": ROOT / f"output/{DS}_high/2c50bb4fcde3462f9d6cbe6516b686c9",
    },
    "DeepSeek max": {
        "model": DS,
        "effort": "max",
        "dir": ROOT / f"output/{DS}_max/4c3229ed86dc4fe6b1ef4b95c64ca68d",
    },
    "Luna none": {
        "model": "gpt-6-luna",
        "effort": "none",
        "dir": ROOT / "output/gpt-6-luna_none/881d8928fd6b489187c11c2a96825229",
    },
    "Luna medium": {
        "model": "gpt-6-luna",
        "effort": "medium",
        "dir": ROOT / "output/gpt-6-luna_medium/d15d5540fd60433cba09542c6e7be429",
    },
}

def report_key(value: object) -> str:
    return re.split(r"[\\/]", str(value))[-1].casefold()


def norm_page(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text in {"", "nan", "None"}:
        return None
    return text[:-2] if re.fullmatch(r"\d+\.0", text) else text


def load_pages(run_dir: Path) -> tuple[dict, dict]:
    """Return page texts and answer-to-page fallbacks keyed by report."""
    pages: dict[str, list[tuple[str, str]]] = {}
    answers: dict[str, dict[str, str]] = {}
    for path in sorted((run_dir / "pdf_results").glob("*.pkl")):
        with path.open("rb") as handle:
            overview = pickle.load(handle)["doc_overview"]
        for row in overview.itertuples(index=False):
            report = report_key(row.report_name)
            page = norm_page(row.page_label)
            text = str(row.page_text or "").strip()
            if page is None:
                continue
            pages.setdefault(report, []).append((page, text))
            answer = getattr(row, "llm_response", None)
            if isinstance(answer, str) and answer:
                answers.setdefault(report, {})[answer.strip()] = page
    return pages, answers


def infer_page(
    record: dict,
    report: str,
    pages: dict,
    answers: dict,
) -> str | None:
    explicit = norm_page(record.get("page_label"))
    if explicit is not None:
        return explicit
    prompt = record.get("prompt") or ""
    hits = [
        (len(text), page)
        for page, text in pages.get(report, [])
        if text and text in prompt
    ]
    if hits:
        return max(hits)[1]
    answer = record.get("content")
    if isinstance(answer, str):
        return answers.get(report, {}).get(answer.strip())
    return None


def load_calls(run: str, config: dict) -> pd.DataFrame:
    pages, answers = load_pages(config["dir"])
    rows = []
    for path in sorted((config["dir"] / "reasoning_traces").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for call_index, line in enumerate(handle):
                record = json.loads(line)
                report = report_key(record["pdf"])
                rows.append({
                    "run": run,
                    "report_key": report,
                    "page": infer_page(record, report, pages, answers),
                    "call_index": call_index,
                    "reasoning": record.get("reasoning_content"),
                    "answer": record.get("content"),
                })
    return pd.DataFrame(rows)


def load_evaluation(run: str, config: dict) -> pd.DataFrame:
    path = config["dir"] / "eval_results_vs_benchmark.csv"
    frame = pd.read_csv(
        path,
        dtype={"page_man": str, "page_number_used_by_llm": str},
    )
    frame["run"] = run
    frame["report_key"] = frame["ReportName"].map(report_key)
    frame["page_gold"] = frame["page_man"].map(norm_page)
    return frame


def build_page_outcomes(evaluations: pd.DataFrame) -> pd.DataFrame:
    gold = evaluations[
        evaluations["value_man"].notna()
        & evaluations["page_gold"].notna()
    ].copy()
    gold["is_found"] = gold["error_value"].eq("true_positive_value")
    outcomes = (
        gold.groupby(
            ["run", "report_key", "ReportName", "page_gold"],
            as_index=False,
        )
        .agg(
            n_gold=("is_found", "size"),
            n_found=("is_found", "sum"),
        )
        .rename(columns={"ReportName": "report", "page_gold": "page"})
    )
    outcomes["n_not_correct"] = outcomes["n_gold"] - outcomes["n_found"]
    outcomes["page_correct"] = outcomes["n_not_correct"].eq(0)
    return outcomes


def comparison_pairs() -> list[tuple[str, str]]:
    """Compare reasoning levels and Luna none against every other run."""
    pairs = []
    by_model: dict[str, list[str]] = {}
    for run, config in RUNS.items():
        by_model.setdefault(config["model"], []).append(run)
    effort_order = {"none": 0, "low": 1, "medium": 2, "high": 3, "max": 4}
    for runs in by_model.values():
        runs.sort(key=lambda name: effort_order[RUNS[name]["effort"]])
        pairs.extend(combinations(runs, 2))
    pairs.extend(
        ("Luna none", run)
        for run in RUNS
        if run != "Luna none" and ("Luna none", run) not in pairs
    )
    return pairs


def compare_pages(page_outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = []
    for baseline, candidate in comparison_pairs():
        left = page_outcomes[page_outcomes["run"] == baseline]
        right = page_outcomes[page_outcomes["run"] == candidate]
        paired = left.merge(
            right,
            on=["report_key", "page"],
            suffixes=("_baseline", "_candidate"),
            how="inner",
            validate="one_to_one",
        )
        paired = paired[
            ~paired["report_key"].isin(EXCLUDED_REPORTS)
        ].copy()
        paired["baseline_run"] = baseline
        paired["candidate_run"] = candidate
        paired["transition"] = [
            (
                "correct_to_correct"
                if baseline_correct and candidate_correct
                else "correct_to_wrong"
                if baseline_correct
                else "wrong_to_correct"
                if candidate_correct
                else "wrong_to_wrong"
            )
            for baseline_correct, candidate_correct in zip(
                paired["page_correct_baseline"],
                paired["page_correct_candidate"],
            )
        ]
        comparisons.append(paired[[
            "baseline_run",
            "candidate_run",
            "report_baseline",
            "report_key",
            "page",
            "n_gold_baseline",
            "n_found_baseline",
            "n_found_candidate",
            "n_not_correct_baseline",
            "n_not_correct_candidate",
            "page_correct_baseline",
            "page_correct_candidate",
            "transition",
        ]].rename(columns={
            "report_baseline": "report",
            "n_gold_baseline": "n_gold",
        }))
    detail = pd.concat(comparisons, ignore_index=True)

    summary = (
        detail.groupby(["baseline_run", "candidate_run", "transition"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            columns=[
                "correct_to_correct",
                "correct_to_wrong",
                "wrong_to_correct",
                "wrong_to_wrong",
            ],
            fill_value=0,
        )
        .reset_index()
    )
    return detail, summary


def plot_summary(summary: pd.DataFrame, output: Path) -> None:
    transitions = [
        "correct_to_correct",
        "correct_to_wrong",
        "wrong_to_correct",
        "wrong_to_wrong",
    ]
    labels = {
        "correct_to_correct": "richtig → richtig",
        "correct_to_wrong": "richtig → falsch",
        "wrong_to_correct": "falsch → richtig",
        "wrong_to_wrong": "falsch → falsch",
    }
    chart = summary.set_index(
        summary["baseline_run"] + " → " + summary["candidate_run"]
    )[transitions].rename(columns=labels)
    ax = chart.plot.barh(
        stacked=True,
        figsize=(11, 6),
        color=["#9ca3af", "#dc2626", "#16a34a", "#4b5563"],
    )
    ax.set(title="Seitenstatus im paarweisen Vergleich", xlabel="Seiten", ylabel="")
    ax.legend(title="", bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=2)
    for container in ax.containers:
        ax.bar_label(container, label_type="center", fmt=lambda value: f"{value:.0f}" if value else "")
    plt.tight_layout()
    plt.savefig(output / "reasoning_level_comparison.png", dpi=180)
    plt.close()


def add_calls(comparisons: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Add both traces and answers as JSON arrays to each pairwise row."""
    for side in ("baseline", "candidate"):
        run_column = f"{side}_run"
        for source, target in (
            ("reasoning", f"{side}_traces"),
            ("answer", f"{side}_answers"),
        ):
            comparisons[target] = [
                json.dumps(
                    calls.loc[
                        (calls["run"] == getattr(row, run_column))
                        & (calls["report_key"] == row.report_key)
                        & (calls["page"] == row.page),
                        source,
                    ].where(lambda values: values.notna(), None).tolist(),
                    ensure_ascii=False,
                )
                for row in comparisons.itertuples(index=False)
            ]
    return comparisons


def main() -> None:
    for run, config in RUNS.items():
        required = [
            config["dir"] / "eval_results_vs_benchmark.csv",
            config["dir"] / "reasoning_traces",
            config["dir"] / "pdf_results",
        ]
        if not all(path.exists() for path in required):
            raise FileNotFoundError(f"{run}: incomplete run directory")

    call_frames = []
    evaluation_frames = []
    for run, config in RUNS.items():
        calls = load_calls(run, config)
        call_frames.append(calls)
        evaluation_frames.append(load_evaluation(run, config))
        assigned = calls["page"].notna().mean()
        print(f"{run}: {len(calls)} calls, {assigned:.1%} assigned to pages")

    calls = pd.concat(call_frames, ignore_index=True)
    evaluations = pd.concat(evaluation_frames, ignore_index=True)
    page_outcomes = build_page_outcomes(evaluations)
    detail, summary = compare_pages(page_outcomes)
    detail = add_calls(detail, calls)
    changed = detail[
        detail["transition"].isin(["correct_to_wrong", "wrong_to_correct"])
    ]

    output = OUTPUT / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output.mkdir(parents=True)

    detail.to_csv(output / "pairwise_page_comparisons.csv", index=False)
    changed.to_csv(output / "changed_label_comparisons.csv", index=False)
    plot_summary(summary, output)
    print(f"Saved error analysis to {output}")


if __name__ == "__main__":
    main()
