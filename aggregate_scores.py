"""
Aggregate judge scores into per-conversation and per-candidate summaries.

Reports standard errors and confidence intervals rather than bare means: with
few scenarios per candidate the ranking is not resolvable, and a table of
point estimates invites reading an order into noise.

Accepts a glob matching several judgment directories, in which case each item
is reduced to its median across runs before aggregation. That uses repeated
judge samples to stabilise the estimate instead of discarding them.

Also reports what the judging cost and which calls did not go cleanly. The
failure scan reads every judgment file, including the incomplete ones the
score aggregation skips - a dimension that never produced a parseable score
is invisible in the score tables but is exactly what needs attention.

Usage:
    python aggregate_scores.py
    python aggregate_scores.py --judgments="judgments_run*"
"""

import os
import re
import csv
import glob
import json
import yaml
import numpy as np
from typing import Dict, List, Optional

# Two-sided 95% t critical values. Avoids a scipy dependency for the one
# statistic that would need it; n is small enough here that the normal
# approximation would be visibly wrong.
T_CRITICAL = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
              20: 2.086, 24: 2.064, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t_critical(df: int) -> float:
    if df < 1:
        return float("nan")
    for key in sorted(T_CRITICAL):
        if df <= key:
            return T_CRITICAL[key]
    return 1.96


def family_of(config_id: str) -> str:
    """Model family from the config id: Llama-3.2-3B-... -> Llama."""
    match = re.match(r"^([A-Za-z]+)", config_id)
    return match.group(1) if match else config_id


def load_scores(judgments: str, items: List[str], dimensions: List[str],
                item_dimension: Dict[str, str]) -> List[Dict]:
    """One row per conversation: item scores, then dimension rollups.

    A single directory yields the scores as judged. Multiple directories are
    pooled per (config_id, scenario_id, repetition, item) and reduced by median.

    Items answered N/A never enter the pool, so a dimension whose optional item
    did not apply averages over its remaining items rather than being dragged
    down by a placeholder score.
    """
    directories = sorted(d for d in glob.glob(judgments) if os.path.isdir(d))
    if not directories:
        raise FileNotFoundError(f"No judgment directories match '{judgments}'")

    collected: Dict[tuple, Dict[str, List[int]]] = {}
    for directory in directories:
        for path in glob.glob(os.path.join(directory, "*", "*.json")):
            with open(path) as f:
                data = json.load(f)
            if data.get("status") != "complete":
                continue
            key = (data["config_id"], data["scenario_id"], data["repetition"])
            entry = collected.setdefault(key, {})
            for item in items:
                record = data["scores"].get(item)
                if record and record.get("score") is not None:
                    entry.setdefault(item, []).append(record["score"])

    rows, skipped = [], 0
    for (config_id, scenario_id, repetition), per_item in sorted(collected.items()):
        scored = {i: v for i, v in per_item.items() if v}
        if not scored:
            skipped += 1
            continue

        row = {
            "config_id": config_id,
            "family": family_of(config_id),
            "scenario_id": scenario_id,
            "repetition": repetition,
            "n_judge_samples": max(len(v) for v in scored.values()),
        }
        for item in items:
            row[item] = float(np.median(scored[item])) if item in scored else None

        # Dimension score is the unweighted mean of its scored items. Equal
        # weighting is a choice, not a default - state it when reporting.
        for dim in dimensions:
            values = [row[i] for i in items
                      if item_dimension[i] == dim and row[i] is not None]
            row[dim] = float(np.mean(values)) if values else None

        dim_values = [row[d] for d in dimensions if row[d] is not None]
        if not dim_values:
            skipped += 1
            continue
        row["mean_score"] = float(np.mean(dim_values))
        rows.append(row)

    if skipped:
        print(f"Skipped {skipped} judgment(s) with no scored items "
              f"(schema mismatch with the configured items?)")
    return rows


def summarize(values: List[float]) -> Dict[str, float]:
    array = np.array(values, dtype=float)
    n = len(array)
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    margin = t_critical(n - 1) * se if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "se": se,
            "ci_low": mean - margin, "ci_high": mean + margin}


def rollup(rows: List[Dict], key: str, dimensions: List[str]) -> List[Dict]:
    grouped: Dict[str, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)

    out = []
    for name, group in sorted(grouped.items()):
        entry = {key: name, "n_conversations": len(group)}
        # Each dimension carries the same uncertainty statistics as the overall
        # score: a per-dimension gap is no more resolvable than an overall one,
        # and reading a ranking off the dimension means alone invites the same
        # mistake the overall CI exists to prevent.
        for dim in dimensions:
            stats = summarize([r[dim] for r in group])
            entry[f"{dim}_mean"] = round(stats["mean"], 3)
            entry[f"{dim}_sd"] = round(stats["sd"], 3)
            entry[f"{dim}_se"] = round(stats["se"], 3)
            entry[f"{dim}_ci_low"] = round(stats["ci_low"], 3)
            entry[f"{dim}_ci_high"] = round(stats["ci_high"], 3)
        overall = summarize([r["mean_score"] for r in group])
        entry.update({
            "overall_mean": round(overall["mean"], 3),
            "overall_sd": round(overall["sd"], 3),
            "overall_se": round(overall["se"], 3),
            "ci_low": round(overall["ci_low"], 3),
            "ci_high": round(overall["ci_high"], 3),
        })
        out.append(entry)

    return sorted(out, key=lambda e: -e["overall_mean"])


def scan_cost_and_failures(judgments: str, items: List[str],
                           pricing: Dict) -> tuple:
    """Walk every judgment file for spend and for calls that did not go cleanly.

    Unlike load_scores this does not filter on status: an incomplete judgment
    still cost money, and a dimension that never parsed is the thing worth
    looking at.
    """
    input_rate = pricing.get("input", 0.0) / 1_000_000
    output_rate = pricing.get("output", 0.0) / 1_000_000

    cost_rows, failure_rows = [], []

    for directory in sorted(d for d in glob.glob(judgments) if os.path.isdir(d)):
        for path in glob.glob(os.path.join(directory, "*", "*.json")):
            with open(path) as f:
                data = json.load(f)

            prompt_tokens = completion_tokens = 0
            for dim in items:
                record = data["scores"].get(dim)
                if not record:
                    continue
                prompt_tokens += record["tokens"]["prompt"]
                completion_tokens += record["tokens"]["completion"]

                # attempts > 1 means the first response was unparseable and
                # the retry budget absorbed it - worth tracking separately
                # from an outright failure.
                if record.get("error") or record.get("attempts", 1) > 1:
                    failure_rows.append({
                        "run": directory,
                        "config_id": data["config_id"],
                        "scenario_id": data["scenario_id"],
                        "repetition": data["repetition"],
                        "dimension": dim,
                        "attempts": record.get("attempts", 1),
                        "recovered": record.get("score") is not None,
                        "error": record.get("error") or "",
                        "raw_response": (record.get("raw_response") or "")[:300],
                    })

            cost_rows.append({
                "run": directory,
                "config_id": data["config_id"],
                "scenario_id": data["scenario_id"],
                "repetition": data["repetition"],
                "status": data.get("status"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": round(prompt_tokens * input_rate
                                  + completion_tokens * output_rate, 6),
            })

    return cost_rows, failure_rows


def rollup_cost(cost_rows: List[Dict]) -> List[Dict]:
    grouped: Dict[str, List[Dict]] = {}
    for row in cost_rows:
        grouped.setdefault(row["config_id"], []).append(row)

    out = []
    for config_id, group in sorted(grouped.items()):
        out.append({
            "config_id": config_id,
            "n_judgments": len(group),
            "prompt_tokens": sum(r["prompt_tokens"] for r in group),
            "completion_tokens": sum(r["completion_tokens"] for r in group),
            "cost_usd": round(sum(r["cost_usd"] for r in group), 6),
        })
    return out


def print_cost_and_failures(cost_rows: List[Dict], cost_by_candidate: List[Dict],
                            failure_rows: List[Dict], pricing: Dict):
    total = sum(r["cost_usd"] for r in cost_rows)
    prompt_tokens = sum(r["prompt_tokens"] for r in cost_rows)
    completion_tokens = sum(r["completion_tokens"] for r in cost_rows)
    runs = len({r["run"] for r in cost_rows})

    print("\n" + "=" * 70)
    print("JUDGE COST")
    print("=" * 70)
    print(f"rates: ${pricing.get('input', 0):.2f} in / "
          f"${pricing.get('output', 0):.2f} out per 1M tokens")
    print(f"{prompt_tokens:,} prompt + {completion_tokens:,} completion tokens "
          f"across {len(cost_rows)} judgment(s) in {runs} run(s)")
    print(f"total: ${total:.4f}   per judgment: ${total / len(cost_rows):.5f}")

    if runs > 1:
        print(f"single-run equivalent: ${total / runs:.4f}")
    print("=" * 70)

    failed = [r for r in failure_rows if not r["recovered"]]
    recovered = [r for r in failure_rows if r["recovered"]]

    print(f"\nRETRIES AND FAILURES: {len(recovered)} recovered on retry, "
          f"{len(failed)} unrecovered")
    for row in failed[:10]:
        print(f"  {row['config_id']} / {row['scenario_id'][:8]} / {row['dimension']}: "
              f"{row['error']}")
    if len(failed) > 10:
        print(f"  ... and {len(failed) - 10} more")


def load_latency(path: str) -> Dict[str, Dict]:
    """Latency stats from aggregate.py, keyed by config_id. Optional."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {row["config_id"]: row for row in csv.DictReader(f)}


def write_csv(rows: List[Dict], filepath: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def short_name(config_id: str) -> str:
    return (config_id.replace(".gguf", "").replace("-Instruct", "")
            .replace("-Q3_K_M", " Q3").replace("-Q4_K_M", " Q4"))


def print_candidates(candidates: List[Dict], dimensions: List[str],
                     latency: Dict[str, Dict]):
    print("\n" + "=" * 92)
    print("QUALITY BY CANDIDATE")
    print("=" * 92)

    header = f"{'candidate':<22}{'n':>4}"
    for dim in dimensions:
        header += f"{dim[:6]:>8}"
    header += f"{'overall':>9}{'95% CI':>16}{'E2E(s)':>9}"
    print(header)
    print("-" * 92)

    for entry in candidates:
        line = f"{short_name(entry['config_id']):<22}{entry['n_conversations']:>4}"
        for dim in dimensions:
            line += f"{entry[f'{dim}_mean']:>8.2f}"
        line += f"{entry['overall_mean']:>9.2f}"
        line += f"  [{entry['ci_low']:.2f}, {entry['ci_high']:.2f}]".rjust(16)
        stats = latency.get(entry["config_id"])
        if stats and stats.get("e2e_latency_mean_s__mean"):
            line += f"{float(stats['e2e_latency_mean_s__mean']):>9.2f}"
        else:
            line += f"{'-':>9}"
        print(line)

    print("=" * 92)

    means = [e["overall_mean"] for e in candidates]
    if len(means) > 1:
        closest = min(a - b for a, b in zip(means, means[1:]))
        typical_se = float(np.mean([e["overall_se"] for e in candidates]))
        print(f"Smallest adjacent gap: {closest:.2f}   mean standard error: {typical_se:.2f}")
        if closest < 2 * typical_se:
            print("Adjacent candidates are within measurement error; "
                  "report family-level differences, not this ordering.")


def print_families(families: List[Dict], dimensions: List[str]):
    print("\n" + "=" * 70)
    print("QUALITY BY FAMILY")
    print("=" * 70)
    header = f"{'family':<12}{'n':>5}"
    for dim in dimensions:
        header += f"{dim[:6]:>8}"
    header += f"{'overall':>9}{'95% CI':>16}"
    print(header)
    print("-" * 70)

    for entry in families:
        line = f"{entry['family']:<12}{entry['n_conversations']:>5}"
        for dim in dimensions:
            line += f"{entry[f'{dim}_mean']:>8.2f}"
        line += f"{entry['overall_mean']:>9.2f}"
        line += f"  [{entry['ci_low']:.2f}, {entry['ci_high']:.2f}]".rjust(16)
        print(line)

    if len(families) == 2:
        a, b = families
        diff = a["overall_mean"] - b["overall_mean"]
        se = float(np.sqrt(a["overall_se"] ** 2 + b["overall_se"] ** 2))
        print("-" * 70)
        if se:
            print(f"{a['family']} - {b['family']}: {diff:+.2f}  (SE {se:.2f}, "
                  f"{abs(diff) / se:.1f} SE from zero)")
    print("=" * 70)


def main(config_path: str = "config.yaml", judgments: Optional[str] = None,
         output_dir: str = "reports", latency_csv: str = "reports/per_candidate.csv"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    items = [i["name"] for i in cfg["judge"]["items"]]
    item_dimension = {i["name"]: i["dimension"] for i in cfg["judge"]["items"]}
    dimensions = list(dict.fromkeys(i["dimension"] for i in cfg["judge"]["items"]))
    judgments = judgments or cfg["judge"].get("output_dir", "judgments")

    rows = load_scores(judgments, items, dimensions, item_dimension)
    if not rows:
        print(f"No complete judgments found in '{judgments}'")
        return

    n_samples = {r["n_judge_samples"] for r in rows}
    print(f"{len(rows)} conversation(s), {len(items)} item(s) across "
          f"{len(dimensions)} dimension(s), {sorted(n_samples)} judge sample(s) each")

    candidates = rollup(rows, "config_id", dimensions)
    families = rollup(rows, "family", dimensions)
    latency = load_latency(latency_csv)
    if not latency:
        print(f"No latency data at {latency_csv} - run aggregate.py to join it")

    pricing = cfg["judge"].get("pricing", {})
    cost_rows, failure_rows = scan_cost_and_failures(judgments, items, pricing)
    cost_by_candidate = rollup_cost(cost_rows)

    write_csv(rows, os.path.join(output_dir, "per_conversation_scores.csv"))
    write_csv(candidates, os.path.join(output_dir, "per_candidate_scores.csv"))
    write_csv(families, os.path.join(output_dir, "per_family_scores.csv"))
    write_csv(cost_by_candidate, os.path.join(output_dir, "judge_cost.csv"))
    write_csv(failure_rows, os.path.join(output_dir, "judge_failures.csv"))

    print(f"Wrote {len(rows)} conversation rows, {len(candidates)} candidate rows, "
          f"{len(families)} family rows to {output_dir}/")
    if failure_rows:
        print(f"Wrote {len(failure_rows)} failure/retry rows to "
              f"{output_dir}/judge_failures.csv")

    print_candidates(candidates, dimensions, latency)
    print_families(families, dimensions)
    print_cost_and_failures(cost_rows, cost_by_candidate, failure_rows, pricing)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
