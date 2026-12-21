"""Compare reasoning levels per gold page and save the traces."""

from __future__ import annotations

import json
import pickle
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "output"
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
EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "max": 4}
TRANSITIONS = [
    "correct_to_correct",
    "correct_to_wrong",
    "wrong_to_correct",
    "wrong_to_wrong",
]


def report_key(value: object) -> str:
    return re.split(r"[\\/]", str(value))[-1].casefold()


def norm_page(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text in {"", "nan", "None"}:
        return None
    return text[:-2] if re.fullmatch(r"\d+\.0", text) else text


def json_scalar(value: object) -> object:
    if value is None or pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def values_differ(expected: object, actual: object) -> bool:
    if pd.isna(expected) and pd.isna(actual):
        return False
    try:
        return float(expected) != float(actual)
    except (TypeError, ValueError):
        return str(expected).strip().casefold() != str(actual).strip().casefold()


def load_pages(run_dir: Path) -> tuple[dict, dict]:
    """Map each report to its page texts and extracted answers."""
    pages: dict[str, list[tuple[str, str]]] = {}
    answers: dict[str, dict[str, str]] = {}
    for path in sorted((run_dir / "pdf_results").glob("*.pkl")):
        with path.open("rb") as handle:
            overview = pickle.load(handle)["doc_overview"]
        for row in overview.itertuples(index=False):
            report = report_key(row.report_name)
            page = norm_page(row.page_label)
            if page is None:
                continue
            text = str(row.page_text or "").strip()
            pages.setdefault(report, []).append((page, text))
            answer = getattr(row, "llm_response", None)
            if isinstance(answer, str) and answer:
                answers.setdefault(report, {})[answer.strip()] = page
    return pages, answers


def infer_page(record: dict, report: str, pages: dict, answers: dict) -> str | None:
    """Assign a call to a page. Current traces do not store page_label."""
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


def load_calls(run: str, run_dir: Path, pages: dict, answers: dict) -> pd.DataFrame:
    rows = []
    for path in sorted((run_dir / "reasoning_traces").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                report = report_key(record["pdf"])
                rows.append({
                    "run": run,
                    "report_key": report,
                    "page": infer_page(record, report, pages, answers),
                    "reasoning": record.get("reasoning_content"),
                    "answer": record.get("content"),
                })
    return pd.DataFrame(rows)


def load_evaluation(run: str, config: dict) -> pd.DataFrame:
    frame = pd.read_csv(
        config["dir"] / "eval_results_vs_benchmark.csv",
        dtype={"page_man": str, "page_number_used_by_llm": str},
    )
    frame["run"] = run
    frame["report_key"] = frame["ReportName"].map(report_key)
    frame["page_gold"] = frame["page_man"].map(norm_page)
    return frame


def comparison_pairs() -> list[tuple[str, str]]:
    """Compare reasoning levels and Luna none against every other run."""
    pairs = []
    by_model: dict[str, list[str]] = {}
    for run, config in RUNS.items():
        by_model.setdefault(config["model"], []).append(run)
    for runs in by_model.values():
        runs.sort(key=lambda name: EFFORT_ORDER[RUNS[name]["effort"]])
        pairs.extend(combinations(runs, 2))
    pairs.extend(
        ("Luna none", run)
        for run in RUNS
        if run != "Luna none" and ("Luna none", run) not in pairs
    )
    return pairs


def page_outcomes(evaluations: pd.DataFrame) -> pd.DataFrame:
    gold = evaluations[
        evaluations["value_man"].notna() & evaluations["page_gold"].notna()
    ].copy()
    gold["found"] = gold["error_value"].eq("true_positive_value")
    outcomes = gold.groupby(
        ["run", "report_key", "ReportName", "page_gold"],
        as_index=False,
    ).agg(n_gold=("found", "size"), n_found=("found", "sum"))
    outcomes = outcomes.rename(columns={"ReportName": "report", "page_gold": "page"})
    outcomes["n_not_correct"] = outcomes["n_gold"] - outcomes["n_found"]
    outcomes["page_correct"] = outcomes["n_not_correct"].eq(0)
    return outcomes


def transition(baseline_correct: bool, candidate_correct: bool) -> str:
    if baseline_correct and candidate_correct:
        return "correct_to_correct"
    if baseline_correct:
        return "correct_to_wrong"
    if candidate_correct:
        return "wrong_to_correct"
    return "wrong_to_wrong"


def compare_pages(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for baseline, candidate in comparison_pairs():
        paired = outcomes[outcomes["run"] == baseline].merge(
            outcomes[outcomes["run"] == candidate],
            on=["report_key", "page"],
            suffixes=("_baseline", "_candidate"),
            validate="one_to_one",
        )
        paired["baseline_run"] = baseline
        paired["candidate_run"] = candidate
        paired["transition"] = [
            transition(left, right)
            for left, right in zip(
                paired["page_correct_baseline"],
                paired["page_correct_candidate"],
            )
        ]
        frames.append(paired.rename(columns={
            "report_baseline": "report",
            "n_gold_baseline": "n_gold",
        })[[
            "baseline_run", "candidate_run", "report", "report_key", "page",
            "n_gold", "n_found_baseline", "n_found_candidate",
            "n_not_correct_baseline", "n_not_correct_candidate",
            "page_correct_baseline", "page_correct_candidate", "transition",
        ]])
    detail = pd.concat(frames, ignore_index=True)
    summary = (
        detail.groupby(["baseline_run", "candidate_run", "transition"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=TRANSITIONS, fill_value=0)
        .reset_index()
    )
    return detail, summary


def json_list(values: pd.Series) -> str:
    return json.dumps(
        [json_scalar(value) for value in values],
        ensure_ascii=False,
    )


def page_call_lookup(calls: pd.DataFrame) -> dict[tuple[str, str, str], tuple[str, str]]:
    lookup = {}
    assigned = calls.dropna(subset=["page"])
    for key, group in assigned.groupby(["run", "report_key", "page"], sort=False):
        lookup[key] = (json_list(group["reasoning"]), json_list(group["answer"]))
    return lookup


def add_calls(detail: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    lookup = page_call_lookup(calls)
    for side in ("baseline", "candidate"):
        traces, answers = [], []
        for row in detail.itertuples(index=False):
            found = lookup.get((getattr(row, f"{side}_run"), row.report_key, row.page))
            traces.append(found[0] if found else "[]")
            answers.append(found[1] if found else "[]")
        detail[f"{side}_traces"] = traces
        detail[f"{side}_answers"] = answers
    return detail


def error_record(row: object) -> dict:
    context = {
        "year": json_scalar(row.year_man),
        "scope": json_scalar(row.scope_man),
    }
    if pd.isna(row.extracted_value_from_llm):
        return {
            "issue": "missing_output",
            "context": context,
            "wrong_fields": {
                "value": {"expected": json_scalar(row.value_man), "actual": None}
            },
        }

    wrong_fields = {}
    for field, expected, actual in (
        ("year", row.year_man, row.extracted_year_from_llm),
        ("scope", row.scope_man, row.extracted_scope_from_llm),
        ("value", row.value_man, row.extracted_value_from_llm),
    ):
        if values_differ(expected, actual):
            wrong_fields[field] = {
                "expected": json_scalar(expected),
                "actual": json_scalar(actual),
            }
    if pd.notna(row.unit_normalized_match) and not bool(row.unit_normalized_match):
        wrong_fields["unit"] = {
            "expected": json_scalar(row.unit_man),
            "actual": json_scalar(row.extracted_unit_from_llm),
        }
    return {
        "issue": "wrong_output",
        "context": context,
        "wrong_fields": wrong_fields,
    }


def incorrect_value_lookup(evaluations: pd.DataFrame) -> dict[tuple, str]:
    errors = evaluations[
        evaluations["value_man"].notna()
        & evaluations["page_gold"].notna()
        & ~evaluations["error_value"].eq("true_positive_value")
    ]
    lookup = {}
    for key, group in errors.groupby(["run", "report_key", "page_gold"]):
        lookup[key] = json.dumps(
            [error_record(row) for row in group.itertuples(index=False)],
            ensure_ascii=False,
        )
    return lookup


def add_incorrect_values(
    detail: pd.DataFrame,
    evaluations: pd.DataFrame,
) -> pd.DataFrame:
    lookup = incorrect_value_lookup(evaluations)
    for side in ("baseline", "candidate"):
        detail[f"{side}_incorrect_values"] = [
            lookup.get((getattr(row, f"{side}_run"), row.report_key, row.page), "[]")
            for row in detail.itertuples(index=False)
        ]
    return detail


def format_wrong_fields(value: str) -> str:
    errors = []
    for record in json.loads(value):
        context = record["context"]
        fields = [
            f"{field}: {values['expected']} → "
            f"{'MISSING' if values['actual'] is None else values['actual']}"
            for field, values in record["wrong_fields"].items()
        ]
        errors.append(
            f"{context['year']}, Scope {context['scope']}: " + ", ".join(fields)
        )
    return " | ".join(errors)


def changed_comparisons(detail: pd.DataFrame) -> pd.DataFrame:
    changed = detail[
        detail["transition"].isin(["correct_to_wrong", "wrong_to_correct"])
    ].copy()
    baseline_wrong = changed["transition"].eq("wrong_to_correct")
    changed["wrong_run"] = changed["baseline_run"].where(
        baseline_wrong, changed["candidate_run"]
    )
    changed["correct_run"] = changed["candidate_run"].where(
        baseline_wrong, changed["baseline_run"]
    )
    wrong_values = changed["baseline_incorrect_values"].where(
        baseline_wrong, changed["candidate_incorrect_values"]
    )
    changed["wrong_fields"] = wrong_values.map(format_wrong_fields)
    return changed.drop(columns=[
        "baseline_incorrect_values",
        "candidate_incorrect_values",
    ])


def output_pages(group: pd.DataFrame, gold_page: str, correct: bool) -> list[str]:
    selected = group[group["error_value"].eq("true_positive_value") == correct]
    pages = [
        page
        for page in selected["page_number_used_by_llm"].map(norm_page)
        if page is not None
    ]
    if not correct and selected["extracted_value_from_llm"].isna().any():
        pages.append(gold_page)
    return list(dict.fromkeys(pages or [gold_page]))


def add_output_calls(
    changed: pd.DataFrame,
    evaluations: pd.DataFrame,
    calls: pd.DataFrame,
) -> pd.DataFrame:
    gold = evaluations[
        evaluations["value_man"].notna() & evaluations["page_gold"].notna()
    ]
    groups = {
        key: group
        for key, group in gold.groupby(["run", "report_key", "page_gold"], sort=False)
    }
    calls_by_report = {
        key: group
        for key, group in calls.groupby(["run", "report_key"], sort=False)
    }

    for role, correct in (("wrong", False), ("correct", True)):
        pages_col, traces_col, answers_col = [], [], []
        for row in changed.itertuples(index=False):
            run = getattr(row, f"{role}_run")
            pages = output_pages(
                groups[(run, row.report_key, row.page)],
                row.page,
                correct,
            )
            report_calls = calls_by_report.get((run, row.report_key))
            if report_calls is None:
                matching = calls.iloc[0:0]
            else:
                matching = report_calls[report_calls["page"].isin(pages)]
            pages_col.append(" | ".join(pages))
            traces_col.append(json_list(matching["reasoning"]))
            answers_col.append(json_list(matching["answer"]))
        changed[f"{role}_run_trace_pages"] = pages_col
        changed[f"{role}_run_traces"] = traces_col
        changed[f"{role}_run_answers"] = answers_col

    changed["same_page_used"] = [
        set(wrong.split(" | ")) == set(correct.split(" | "))
        for wrong, correct in zip(
            changed["wrong_run_trace_pages"],
            changed["correct_run_trace_pages"],
        )
    ]
    return changed.drop(columns=[
        "baseline_traces", "baseline_answers",
        "candidate_traces", "candidate_answers",
    ])


def plot_summary(summary: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "correct_to_correct": "richtig → richtig",
        "correct_to_wrong": "richtig → falsch",
        "wrong_to_correct": "falsch → richtig",
        "wrong_to_wrong": "falsch → falsch",
    }
    chart = summary.set_index(
        summary["baseline_run"] + " → " + summary["candidate_run"]
    )[TRANSITIONS].rename(columns=labels)
    ax = chart.plot.barh(
        stacked=True,
        figsize=(11, 6),
        color=["#9ca3af", "#dc2626", "#16a34a", "#4b5563"],
    )
    ax.set(title="Seitenstatus im paarweisen Vergleich", xlabel="Seiten", ylabel="")
    ax.legend(title="", bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=2)
    for container in ax.containers:
        ax.bar_label(
            container,
            label_type="center",
            fmt=lambda value: f"{value:.0f}" if value else "",
        )
    plt.tight_layout()
    plt.savefig(output / "reasoning_level_comparison.png", dpi=180)
    plt.close()


def main() -> None:
    for run, config in RUNS.items():
        required = [
            config["dir"] / "eval_results_vs_benchmark.csv",
            config["dir"] / "reasoning_traces",
            config["dir"] / "pdf_results",
        ]
        if not all(path.exists() for path in required):
            raise FileNotFoundError(f"{run}: incomplete run directory")

    calls = []
    evaluations = []
    for run, config in RUNS.items():
        pages, answers = load_pages(config["dir"])
        run_calls = load_calls(run, config["dir"], pages, answers)
        calls.append(run_calls)
        evaluations.append(load_evaluation(run, config))
        assigned = run_calls["page"].notna().mean()
        print(f"{run}: {len(run_calls)} calls, {assigned:.1%} assigned to pages")

    calls = pd.concat(calls, ignore_index=True)
    evaluations = pd.concat(evaluations, ignore_index=True)
    detail, summary = compare_pages(page_outcomes(evaluations))
    detail = add_calls(detail, calls)
    detail = add_incorrect_values(detail, evaluations)
    changed = add_output_calls(changed_comparisons(detail), evaluations, calls)

    output = OUTPUT / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output.mkdir(parents=True)
    detail.to_csv(output / "pairwise_page_comparisons.csv", index=False)
    changed.to_csv(output / "changed_label_comparisons.csv", index=False)
    plot_summary(summary, output)
    print(f"Saved error analysis to {output}")


if __name__ == "__main__":
    main()
