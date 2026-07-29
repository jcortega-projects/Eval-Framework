"""
Absolute judge scoring.

Scores completed transcripts 1-5 on each of the narrow behaviours that make up
Hill's Exploration-Insight-Action dimensions. One judge call per item per
conversation: a single blended call lets a strong showing on one behaviour
inflate the others, and scoring narrow behaviours rather than whole dimensions
gives both more resolution and a more stable composite.

Items are declared in config.yaml, each tagged with the dimension it rolls up
into. An item marked optional may be answered N/A when the behaviour never
arose; aggregation drops it from that conversation rather than scoring it 1.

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

# Conditional items answer N/A when the behaviour does not arise in a
# conversation. Matched before the score pattern so "N/A" is never mistaken
# for a missing score and retried.
NOT_APPLICABLE_RE = re.compile(r"#+\s*Score\b[^A-Za-z0-9]{0,20}N\s*/?\s*A\b", re.IGNORECASE)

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


def score_item(judge: CloudAdapter, template: str, conversation: str,
                    temperature: float, max_tokens: int, seed: Optional[int],
                    max_retries: int, optional: bool = False) -> Dict:
    """Run one item to a parsed score, retrying only on parse failure.

    An optional item may come back N/A when the behaviour never arose in the
    conversation. That is a resolved answer, not a failure: it is recorded and
    dropped from the dimension average rather than scored 1, which would
    penalise a conversation for a behaviour it had no occasion to show.
    """
    prompt = template.replace("{conversation}", conversation)
    record = {
        "score": None,
        "not_applicable": False,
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

        if optional and NOT_APPLICABLE_RE.search(result.text or ""):
            record["not_applicable"] = True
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


def judge_transcript(transcript: Dict, judge: CloudAdapter, items: List[Dict],
                     templates: Dict[str, str], judge_cfg: Dict) -> Dict:
    conversation = render_conversation(transcript["turns"])

    scores = {}
    for item in items:
        name = item["name"]
        record = score_item(
            judge=judge,
            template=templates[name],
            conversation=conversation,
            temperature=judge_cfg.get("temperature", 0.0),
            max_tokens=judge_cfg.get("max_tokens", 1024),
            seed=judge_cfg.get("seed"),
            max_retries=judge_cfg.get("max_retries", 1),
            optional=item.get("optional", False),
        )
        # Carried on the record so aggregation can roll items up without
        # re-reading the config the judgment was produced under.
        record["dimension"] = item["dimension"]
        scores[name] = record

    complete = all(s["score"] is not None or s["not_applicable"] for s in scores.values())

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
    items = judge_cfg["items"]
    templates = {i["name"]: load_prompt_template(i["prompt_file"]) for i in items}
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
          f"{len(items)} item(s) with {judge_cfg['model']}\n")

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
        judgment = judge_transcript(transcript, judge, items, templates, judge_cfg)

        with open(output_path, "w") as f:
            json.dump(judgment, f, indent=2)

        summary = "  ".join(
            f"{name}={rec['score'] if rec['score'] is not None else ('N/A' if rec['not_applicable'] else 'FAIL')}"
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


def main(config_path: str = "config.yaml", output_dir: Optional[str] = None,
         judge_model: Optional[str] = None):
    """Load config and score all completed transcripts.

    output_dir and judge_model override the configured values, which is how
    repeated runs for the reliability measurement are kept separate without
    editing the config between them. Crossing providers still needs base_url
    and api_key_env changed in the config.
    """
    load_dotenv()
    cfg = load_config(config_path)

    judge_cfg = dict(cfg["judge"])
    if output_dir:
        judge_cfg["output_dir"] = output_dir
    if judge_model:
        judge_cfg["model"] = judge_model

    run_judging(transcripts_dir=cfg["output_dir"], judge_cfg=judge_cfg)


if __name__ == "__main__":
    import fire
    fire.Fire(main)