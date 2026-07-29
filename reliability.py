"""
Judge reliability.

Quantifies how much a score moves when the same conversation is judged more
than once with identical prompts. Gemini's OpenAI-compatible endpoint rejects
the `seed` parameter, so temperature 0 is the only determinism control
available, and it does not guarantee identical output.

Reads several judgment directories produced by repeated judge.py runs and
reports agreement per dimension plus how much candidate rankings shuffle
between runs. Run once to characterise the judge; the main study can then use
single-sample judging with a measured error bar rather than an assumed one.

Pointing this at directories judged by *different* models measures inter-rater
agreement instead of intra-rater stability. Same arithmetic, different claim.

Usage:
    python judge.py --output_dir=judgments_run1     # repeat N times
    python reliability.py
    python reliability.py --run_glob="judgments_run*" --output_dir=reports
"""

import os
import csv
import glob
import json
import yaml
import numpy as np
from typing import Dict, List, Tuple


def discover_runs(run_glob: str) -> List[str]:
    runs = sorted(d for d in glob.glob(run_glob) if os.path.isdir(d))
    if len(runs) < 2:
        raise RuntimeError(
            f"Need at least 2 judgment directories matching '{run_glob}', found {len(runs)}. "
            f"Produce them with: python judge.py --output_dir=judgments_runN"
        )
    return runs


def load_samples(runs: List[str], dimensions: List[str]) -> Dict[Tuple[str, str, str], List[int]]:
    """Collect scores keyed by (config_id, scenario_id, dimension).

    Items missing from any run - a failed judgment, or a transcript added
    between runs - are dropped rather than compared on unequal sample counts,
    which would bias the agreement rate upward.
    """
    samples: Dict[Tuple[str, str, str], List[int]] = {}

    for run in runs:
        for path in glob.glob(os.path.join(run, "*", "*.json")):
            with open(path) as f:
                data = json.load(f)
            if data.get("status") != "complete":
                continue
            for dim in dimensions:
                record = data["scores"].get(dim)
                if not record or record.get("score") is None:
                    continue
                key = (data["config_id"], data["scenario_id"], dim)
                samples.setdefault(key, []).append(record["score"])

    n_runs = len(runs)
    complete = {k: v for k, v in samples.items() if len(v) == n_runs}
    dropped = len(samples) - len(complete)
    if dropped:
        print(f"Dropped {dropped} item(s) not present in all {n_runs} runs")
    return complete


def icc_one_way(score_matrix: np.ndarray) -> float:
    """ICC(1,1), one-way random effects.

    Ratio of between-item variance to total variance: 1.0 means repeated
    judgments of the same conversation agree perfectly, 0.0 means a score
    carries no more information than a random draw. Raw standard deviation
    cannot make that distinction, since the same sd means something different
    on a compressed scale than on a well-spread one.
    """
    n, k = score_matrix.shape
    if n < 2 or k < 2:
        return float("nan")

    grand_mean = score_matrix.mean()
    item_means = score_matrix.mean(axis=1)

    ms_between = k * ((item_means - grand_mean) ** 2).sum() / (n - 1)
    ms_within = ((score_matrix - item_means[:, None]) ** 2).sum() / (n * (k - 1))

    denominator = ms_between + (k - 1) * ms_within
    return float((ms_between - ms_within) / denominator) if denominator else float("nan")


def summarize(vectors: List[List[int]], label: str) -> Dict:
    matrix = np.array(vectors, dtype=float)
    ranges = matrix.max(axis=1) - matrix.min(axis=1)

    return {
        "dimension": label,
        "n_items": len(vectors),
        "n_samples": matrix.shape[1],
        "exact_agreement_pct": round(float(np.mean([len(set(v)) == 1 for v in vectors]) * 100), 1),
        "within_item_sd": round(float(np.mean(matrix.std(axis=1))), 3),
        "mean_range": round(float(ranges.mean()), 3),
        "max_range": int(ranges.max()),
        "icc": round(icc_one_way(matrix), 3),
    }


def candidate_means_per_run(runs: List[str], dimensions: List[str]) -> Dict[str, Dict[str, float]]:
    """Overall score per candidate, per run - the number a ranking would use."""
    means: Dict[str, Dict[str, float]] = {}

    for run in runs:
        per_candidate: Dict[str, List[float]] = {}
        for path in glob.glob(os.path.join(run, "*", "*.json")):
            with open(path) as f:
                data = json.load(f)
            if data.get("status") != "complete":
                continue
            scores = [data["scores"][d]["score"] for d in dimensions
                      if data["scores"].get(d, {}).get("score") is not None]
            if scores:
                per_candidate.setdefault(data["config_id"], []).append(float(np.mean(scores)))
        for config_id, values in per_candidate.items():
            means.setdefault(config_id, {})[run] = float(np.mean(values))

    return means


def write_csv(rows: List[Dict], filepath: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def print_reliability(summaries: List[Dict], runs: List[str]):
    print("\n" + "=" * 78)
    print(f"JUDGE RELIABILITY  ({len(runs)} runs)")
    print("=" * 78)
    print(f"{'dimension':<14}{'items':>7}{'agree':>8}{'sd':>8}{'mean rng':>10}{'max rng':>9}{'ICC':>8}")
    print("-" * 78)
    for s in summaries:
        print(f"{s['dimension']:<14}{s['n_items']:>7}{s['exact_agreement_pct']:>7.0f}%"
              f"{s['within_item_sd']:>8.2f}{s['mean_range']:>10.2f}"
              f"{s['max_range']:>9}{s['icc']:>8.2f}")
    print("=" * 78)


def print_rank_stability(means: Dict[str, Dict[str, float]], runs: List[str]):
    if not means:
        return

    print("\nCANDIDATE MEAN AND RANK, PER RUN")
    print("-" * 78)

    pooled = {c: float(np.mean(list(v.values()))) for c, v in means.items()}
    ordered = sorted(pooled, key=lambda c: -pooled[c])

    ranks: Dict[str, Dict[str, int]] = {}
    for run in runs:
        by_score = sorted(means, key=lambda c: -means[c].get(run, float("-inf")))
        for position, config_id in enumerate(by_score, 1):
            ranks.setdefault(config_id, {})[run] = position

    print(f"{'candidate':<36}{'pooled':>8}{'spread':>8}   ranks")
    for config_id in ordered:
        values = [means[config_id][r] for r in runs if r in means[config_id]]
        spread = max(values) - min(values)
        rank_str = " ".join(str(ranks[config_id][r]) for r in runs)
        print(f"{config_id[:35]:<36}{pooled[config_id]:>8.2f}{spread:>8.2f}   {rank_str}")

    spreads = [max(v.values()) - min(v.values()) for v in means.values()]
    sorted_means = sorted(pooled.values(), reverse=True)
    closest = min((a - b for a, b in zip(sorted_means, sorted_means[1:])), default=float("nan"))

    print("-" * 78)
    print(f"Largest run-to-run swing in a candidate mean: {max(spreads):.2f}")
    print(f"Smallest gap between adjacent candidates:     {closest:.2f}")
    if closest < max(spreads):
        print("Adjacent candidates are closer than the judge's own run-to-run variation;\n"
              "treat that ordering as unresolved.")


def main(config_path: str = "config.yaml", run_glob: str = "judgments_run*",
         output_dir: str = "reports"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    dimensions = [i["name"] for i in cfg["judge"]["items"]]
    runs = discover_runs(run_glob)
    print(f"Runs: {', '.join(runs)}")

    samples = load_samples(runs, dimensions)
    if not samples:
        print("No complete items found across runs")
        return

    summaries = []
    for dim in dimensions:
        vectors = [v for k, v in samples.items() if k[2] == dim]
        if vectors:
            summaries.append(summarize(vectors, dim))
    summaries.append(summarize(list(samples.values()), "ALL"))

    item_rows = [
        {
            "config_id": config_id,
            "scenario_id": scenario_id,
            "dimension": dimension,
            **{f"run{i + 1}": s for i, s in enumerate(scores)},
            "sd": round(float(np.std(scores)), 3),
            "range": int(max(scores) - min(scores)),
        }
        for (config_id, scenario_id, dimension), scores in sorted(samples.items())
    ]

    write_csv(summaries, os.path.join(output_dir, "judge_reliability.csv"))
    write_csv(item_rows, os.path.join(output_dir, "judge_reliability_items.csv"))

    print(f"\nWrote {len(summaries)} summary rows to {output_dir}/judge_reliability.csv")
    print(f"Wrote {len(item_rows)} item rows to {output_dir}/judge_reliability_items.csv")

    print_reliability(summaries, runs)
    print_rank_stability(candidate_means_per_run(runs, dimensions), runs)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
