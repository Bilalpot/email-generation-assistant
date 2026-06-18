"""End-to-end evaluation harness.

Runs every scenario through two approaches (Model A vs Model B by default),
scores each generated email with the three custom metrics, and writes:

    results/results.json          - full results (emails, per-metric detail)
    results/results.csv           - flat per-scenario per-metric scores
    results/metric_definitions.json - definition + logic for each metric
    results/comparison.md         - averages, winner, and failure-mode analysis

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python src/evaluate.py
    python src/evaluate.py --compare-strategies   # Opus advanced vs baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from generator import Approach, generate_email
from metrics import METRIC_DEFINITIONS, score_email

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "scenarios.json"
RESULTS_DIR = ROOT / "results"

# Default comparison: Model A vs Model B, same advanced prompt.
MODEL_COMPARISON = [
    Approach(name="Opus 4.8 (advanced)", model="claude-opus-4-8", strategy="advanced"),
    Approach(name="Haiku 4.5 (advanced)", model="claude-haiku-4-5", strategy="advanced"),
]

# Alternative: same model, advanced prompt vs naive baseline prompt. This
# isolates the value of the prompt engineering itself.
STRATEGY_COMPARISON = [
    Approach(name="Opus 4.8 (advanced)", model="claude-opus-4-8", strategy="advanced"),
    Approach(name="Opus 4.8 (baseline)", model="claude-opus-4-8", strategy="baseline"),
]

METRIC_KEYS = ["fact_coverage", "tone_accuracy", "conciseness_fluency"]


def run(approaches: list[Approach]) -> dict:
    scenarios = json.loads(DATA_FILE.read_text())
    results: dict = {"approaches": [a.name for a in approaches], "scenarios": []}

    for scenario in scenarios:
        sid = scenario["id"]
        print(f"\n=== Scenario {sid}: {scenario['intent']} ===")
        scenario_result = {
            "id": sid,
            "intent": scenario["intent"],
            "tone": scenario["tone"],
            "key_facts": scenario["key_facts"],
            "reference_email": scenario["reference_email"],
            "outputs": {},
        }

        for approach in approaches:
            print(f"  -> {approach.name} ... ", end="", flush=True)
            email = generate_email(
                approach,
                scenario["intent"],
                scenario["key_facts"],
                scenario["tone"],
            )
            scores = score_email(
                email.body,
                scenario["key_facts"],
                scenario["tone"],
                scenario["reference_email"]["body"],
            )
            scenario_result["outputs"][approach.name] = {
                "subject": email.subject,
                "body": email.body,
                "reasoning": email.reasoning,
                "scores": {
                    "fact_coverage": scores.fact_coverage,
                    "tone_accuracy": scores.tone_accuracy,
                    "conciseness_fluency": scores.conciseness_fluency,
                    "composite": scores.composite,
                },
            }
            print(
                f"fact={scores.fact_coverage['score']} "
                f"tone={scores.tone_accuracy['score']} "
                f"c&f={scores.conciseness_fluency['score']} "
                f"composite={scores.composite}"
            )

        results["scenarios"].append(scenario_result)

    results["averages"] = _compute_averages(results, approaches)
    return results


def _compute_averages(results: dict, approaches: list[Approach]) -> dict:
    averages: dict = {}
    n = len(results["scenarios"])
    for approach in approaches:
        sums = {k: 0.0 for k in METRIC_KEYS}
        composite_sum = 0.0
        for s in results["scenarios"]:
            out = s["outputs"][approach.name]["scores"]
            for k in METRIC_KEYS:
                sums[k] += out[k]["score"]
            composite_sum += out["composite"]
        averages[approach.name] = {
            **{k: round(sums[k] / n, 1) for k in METRIC_KEYS},
            "composite": round(composite_sum / n, 1),
        }
    return averages


def write_outputs(results: dict, approaches: list[Approach]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    (RESULTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    (RESULTS_DIR / "metric_definitions.json").write_text(
        json.dumps(METRIC_DEFINITIONS, indent=2)
    )

    # Flat CSV: one row per (scenario, approach).
    with (RESULTS_DIR / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_id",
                "intent",
                "tone",
                "approach",
                "fact_coverage",
                "tone_accuracy",
                "conciseness_fluency",
                "composite",
            ]
        )
        for s in results["scenarios"]:
            for approach in approaches:
                sc = s["outputs"][approach.name]["scores"]
                writer.writerow(
                    [
                        s["id"],
                        s["intent"],
                        s["tone"],
                        approach.name,
                        sc["fact_coverage"]["score"],
                        sc["tone_accuracy"]["score"],
                        sc["conciseness_fluency"]["score"],
                        sc["composite"],
                    ]
                )

    _write_comparison(results, approaches)
    print(f"\nWrote results to {RESULTS_DIR}/")


def _write_comparison(results: dict, approaches: list[Approach]) -> None:
    averages = results["averages"]
    a, b = approaches[0].name, approaches[1].name
    avg_a, avg_b = averages[a], averages[b]

    winner = a if avg_a["composite"] >= avg_b["composite"] else b
    loser = b if winner == a else a

    lines = ["# Comparative Analysis\n"]
    lines.append(f"Approaches compared: **{a}** vs **{b}**\n")

    lines.append("## Average scores (10 scenarios)\n")
    lines.append("| Metric | " + a + " | " + b + " |")
    lines.append("|---|---|---|")
    rows = [
        ("Fact Coverage", "fact_coverage"),
        ("Tone Accuracy", "tone_accuracy"),
        ("Conciseness & Fluency", "conciseness_fluency"),
        ("**Composite**", "composite"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | {avg_a[key]} | {avg_b[key]} |")
    lines.append("")

    # Which approach won each metric.
    lines.append("## Per-metric winner\n")
    for label, key in rows[:3]:
        if avg_a[key] > avg_b[key]:
            w = f"{a} (+{round(avg_a[key] - avg_b[key], 1)})"
        elif avg_b[key] > avg_a[key]:
            w = f"{b} (+{round(avg_b[key] - avg_a[key], 1)})"
        else:
            w = "tie"
        lines.append(f"- **{label}:** {w}")
    lines.append("")

    # Biggest failure mode of the lower-performing approach: its weakest metric
    # and the scenario where it lost by the most.
    weakest_key = min(METRIC_KEYS, key=lambda k: averages[loser][k])
    weakest_label = METRIC_DEFINITIONS[weakest_key]["name"]

    worst_gap = None
    for s in results["scenarios"]:
        l_score = s["outputs"][loser]["scores"][weakest_key]["score"]
        w_score = s["outputs"][winner]["scores"][weakest_key]["score"]
        gap = w_score - l_score
        if worst_gap is None or gap > worst_gap["gap"]:
            worst_gap = {"gap": gap, "scenario": s, "l_score": l_score, "w_score": w_score}

    lines.append("## Biggest failure mode of the lower-performing approach\n")
    lines.append(
        f"The lower-performing approach was **{loser}** "
        f"(composite {averages[loser]['composite']} vs "
        f"{averages[winner]['composite']}).\n"
    )
    lines.append(
        f"Its weakest metric was **{weakest_label}** "
        f"(avg {averages[loser][weakest_key]}). "
    )
    if worst_gap and worst_gap["gap"] > 0:
        sc = worst_gap["scenario"]
        lines.append(
            f"The starkest single example was scenario {sc['id']} "
            f"(\"{sc['intent']}\"), where {loser} scored "
            f"{worst_gap['l_score']} vs {winner}'s {worst_gap['w_score']} "
            f"on {weakest_label}."
        )
        # Surface concrete evidence for fact-coverage failures.
        if weakest_key == "fact_coverage":
            detail = sc["outputs"][loser]["scores"]["fact_coverage"]
            missed = [d["fact"] for d in detail.get("detail", []) if not d["covered"]]
            if missed:
                lines.append("\nFacts it dropped in that scenario:")
                for m in missed:
                    lines.append(f"  - {m}")
            if detail.get("hallucinations"):
                lines.append("\nFacts it invented:")
                for h in detail["hallucinations"]:
                    lines.append(f"  - {h}")
    lines.append("")

    lines.append("## Recommendation\n")
    margin = round(abs(avg_a["composite"] - avg_b["composite"]), 1)
    lines.append(
        f"Based on the composite custom-metric score, **{winner}** is the "
        f"recommended approach for production (composite {averages[winner]['composite']} "
        f"vs {averages[loser]['composite']}, a {margin}-point margin). See the "
        "report for the cost/quality trade-off discussion."
    )
    lines.append("")

    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description="Email assistant evaluation")
    parser.add_argument(
        "--compare-strategies",
        action="store_true",
        help="Compare advanced vs baseline prompt on the same model "
        "(default compares two models with the advanced prompt).",
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: set ANTHROPIC_API_KEY before running.", file=sys.stderr)
        return 1

    approaches = STRATEGY_COMPARISON if args.compare_strategies else MODEL_COMPARISON
    print(f"Comparing: {approaches[0].name}  vs  {approaches[1].name}")

    results = run(approaches)
    write_outputs(results, approaches)

    print("\n--- Composite averages ---")
    for name, avg in results["averages"].items():
        print(f"  {name}: {avg['composite']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
