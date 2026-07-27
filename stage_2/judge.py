"""
Absolute judge scoring.

Scores completed transcripts 1-5 on each dimension of Hill's
Exploration-Insight-Action framework. One judge call per dimension per
conversation: a single blended call lets a strong showing on one dimension
inflate the others.

Judgments are written to judgments/{config_id}/{scenario_id}_rep{N}.json and
the runner is resumable - only records with status "complete" are skipped, so
a conversation whose judging partially failed is retried on the next run.
"""

import os
import re
import json
import yaml
from typing import List, Dict, Optional, Tuple
from adapters.cloud import CloudAdapter
from dotenv import load_dotenv


# Tolerant of markdown noise around the value: "## Score: 4", "## Score\n**4**".
SCORE_RE = re.compile(r"#+\s*Score\b[^0-9]{0,20}([1-5])", re.IGNORECASE)
REASONING_RE = re.compile(r"#+\s*Reasoning\s*:?\s*(.+?)(?=#+\s*Score|\Z)", re.IGNORECASE | re.DOTALL)

RETRY_SUFFIX = (
    "\n\nYour previous response did not contain a parseable score. "
    "Respond again in the required format, ending with a '## Score' heading "
    "followed by a single integer from 1 to 5."
)


def load_prompt_template(filepath: str) -> str:
    with open(filepath) as f:
        return f.read().strip()


def load_transcripts(transcripts_dir: str) -> List[Dict]:
    transcripts = []
    for config_dir in sorted(os.listdir(transcripts_dir)):
        config_path = os.path.join(transcripts_dir, config_dir)
        if not os.path.isdir(config_path):
            continue
        for filename in sorted(os.listdir(config_path)):
            if not filename.endswith(".json"):
                continue
            with open(os.path.join(config_path, filename)) as f:
                data = json.load(f)
            if data.get("status") == "complete":
                transcripts.append(data)
    return transcripts


def render_conversation(turns: List[Dict]) -> str:
    """Render a transcript for the judge.

    Role labels only. The judge never sees config_id, model path, or
    quantization - scores must not be attributable to a known candidate.
    """
    lines = []
    for turn in turns:
        label = "Supporter" if turn["role"] == "supporter" else "Seeker"
        lines.append(f"{label}: {turn['text'].strip()}")
    return "\n\n".join(lines)


def parse_judgment(text: str) -> Tuple[Optional[int], Optional[str]]:
    score_match = SCORE_RE.search(text or "")
    score = int(score_match.group(1)) if score_match else None

    reasoning_match = REASONING_RE.search(text or "")
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None

    return score, reasoning


def score_dimension(judge: CloudAdapter, template: str, conversation: str,
                    temperature: float, max_tokens: int, seed: Optional[int],
                    max_retries: int) -> Dict:
    """Run one dimension to a parsed score, retrying only on parse failure."""
    prompt = template.replace("{conversation}", conversation)
    record = {
        "score": None,
        "reasoning": None,
        "attempts": 0,
        "tokens": {"prompt": 0, "completion": 0},
        "wall_clock_s": 0.0,
        "error": None,
        "raw_response": None,
    }

    for attempt in range(max_retries + 1):
        result = judge.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        record["attempts"] = attempt + 1
        record["tokens"]["prompt"] += result.prompt_tokens
        record["tokens"]["completion"] += result.completion_tokens
        record["wall_clock_s"] += result.wall_clock_seconds

        if result.error:
            # API-level failure. Retrying here would burn the retry budget
            # meant for format violations; leave it for the next run.
            record["error"] = result.error
            return record

        score, reasoning = parse_judgment(result.text)
        if score is not None:
            record["score"] = score
            record["reasoning"] = reasoning
            return record

        record["raw_response"] = result.text
        prompt = prompt + RETRY_SUFFIX

    record["error"] = f"no parseable score after {record['attempts']} attempt(s)"
    return record


def get_output_path(output_dir: str, config_id: str, scenario_id: str, repetition: int) -> str:
    config_dir = os.path.join(output_dir, config_id)
    os.makedirs(config_dir, exist_ok=True)
    return os.path.join(config_dir, f"{scenario_id}_rep{repetition}.json")


def is_completed(output_path: str) -> bool:
    if not os.path.exists(output_path):
        return False
    try:
        with open(output_path) as f:
            data = json.load(f)
        return data.get("status") == "complete"
    except (json.JSONDecodeError, KeyError):
        return False


def judge_transcript(transcript: Dict, judge: CloudAdapter, dimensions: List[Dict],
                     templates: Dict[str, str], judge_cfg: Dict) -> Dict:
    conversation = render_conversation(transcript["turns"])

    scores = {}
    for dimension in dimensions:
        name = dimension["name"]
        scores[name] = score_dimension(
            judge=judge,
            template=templates[name],
            conversation=conversation,
            temperature=judge_cfg.get("temperature", 0.0),
            max_tokens=judge_cfg.get("max_tokens", 1024),
            seed=judge_cfg.get("seed"),
            max_retries=judge_cfg.get("max_retries", 1),
        )

    complete = all(s["score"] is not None for s in scores.values())

    return {
        "schema_version": 1,
        "transcript_id": transcript.get("transcript_id"),
        "config_id": transcript["config_id"],
        "scenario_id": transcript["scenario_id"],
        "repetition": transcript["repetition"],
        "judge": {
            "model": judge_cfg["model"],
            "temperature": judge_cfg.get("temperature", 0.0),
            "seed": judge_cfg.get("seed"),
        },
        "status": "complete" if complete else "failed",
        "scores": scores,
    }


def run_judging(transcripts_dir: str, judge_cfg: Dict):
    dimensions = judge_cfg["dimensions"]
    templates = {d["name"]: load_prompt_template(d["prompt_file"]) for d in dimensions}
    output_dir = judge_cfg.get("output_dir", "judgments")

    judge = CloudAdapter(
        model_name=judge_cfg["model"],
        api_key_env=judge_cfg.get("api_key_env", "OPENAI_API_KEY"),
        base_url=judge_cfg.get("base_url"),
    )

    transcripts = load_transcripts(transcripts_dir)
    if not transcripts:
        print(f"No completed transcripts found in {transcripts_dir}/")
        return

    print(f"Judging {len(transcripts)} conversation(s) on "
          f"{len(dimensions)} dimension(s) with {judge_cfg['model']}\n")

    completed = skipped = failed = 0

    for i, transcript in enumerate(transcripts, 1):
        config_id = transcript["config_id"]
        scenario_id = transcript["scenario_id"]
        repetition = transcript["repetition"]

        output_path = get_output_path(output_dir, config_id, scenario_id, repetition)
        if is_completed(output_path):
            skipped += 1
            continue

        print(f"[{i}/{len(transcripts)}] {config_id} / {scenario_id} rep{repetition}")
        judgment = judge_transcript(transcript, judge, dimensions, templates, judge_cfg)

        with open(output_path, "w") as f:
            json.dump(judgment, f, indent=2)

        summary = "  ".join(
            f"{name}={rec['score'] if rec['score'] is not None else 'FAIL'}"
            for name, rec in judgment["scores"].items()
        )
        print(f"    {summary}")

        for name, rec in judgment["scores"].items():
            if rec["error"]:
                print(f"    {name}: {rec['error']}")

        if judgment["status"] == "complete":
            completed += 1
        else:
            failed += 1

    print(f"\nDone. completed={completed}, skipped={skipped}, failed={failed}")
    if failed:
        print("Re-run to retry failed judgments; completed ones are skipped.")


def load_config(config_path: str = "config.yaml") -> Dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main(config_path: str = "config.yaml"):
    """Load config and score all completed transcripts."""
    load_dotenv()
    cfg = load_config(config_path)
    run_judging(transcripts_dir=cfg["output_dir"], judge_cfg=cfg["judge"])


if __name__ == "__main__":
    import fire
    fire.Fire(main)