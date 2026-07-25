# Eval-Framework

A two-stage evaluation framework for selecting a local LLM configuration to run as an emotional support dialogue agent on a Pepper social robot.

The problem it addresses: you have N candidate configurations — different model families, sizes, and quantization levels — and evaluating all of them on dialogue quality is expensive, because every conversation needs a cloud-hosted simulated help-seeker. The framework splits that decision in two.

| | [Stage I](stage_1/) | [Stage II](stage_2/) |
|---|---|---|
| **Question** | Which configurations can the hardware actually run well? | Which of those holds the best conversation? |
| **Method** | `llama-bench` throughput sweep + a load/memory probe | Multi-turn simulated conversations, LLM-judged |
| **Cost** | Wall-clock only, no API calls | Cloud API calls for the seeker and judge |
| **Output** | Per-model throughput, memory, load time, estimated per-turn latency | Per-conversation and per-candidate quality and latency stats |
| **Decision** | Cut N candidates to M finalists | Rank the finalists |

Stage I is a screen, not a prediction: it measures relative hardware capability so that Stage II's budget is spent only on configurations that could plausibly run on the robot in real time.

## Quick start

```bash
conda create -n esc-judge python=3.11 -y
conda activate esc-judge
pip install -r requirements.txt
```

Put GGUF files in `models/` — it is shared by both stages, so each model is stored once.

**Stage I** (run from `stage_1/`):

```bash
python run_bench.py && python aggregate.py
```

Copy the candidates the screening table marks as within budget into `stage_2/config.yaml`.

**Stage II** (run from `stage_2/`, needs an API key in `stage_2/.env`):

```bash
python run_generation.py && python aggregate.py
```

Each stage is run from its own directory — config paths are resolved relative to the stage.

## Repository layout

```
requirements.txt          # Shared by both stages
models/                   # GGUF files, shared by both stages (gitignored)
stage_1/                  # Quantitative hardware screening
  bench_config.yaml
  run_bench.py            # llama-bench sweep per candidate
  probe.py                # llama-server load time and memory probe
  aggregate.py
  results/  reports/      # (gitignored)
stage_2/                  # Dialogue quality evaluation
  adapters/
    local_llama.py        # Candidate adapter — starts llama-server, talks via HTTP
    cloud.py              # Cloud adapter — any OpenAI-compatible provider
  run_generation.py
  aggregate.py
  config.yaml
  data/                   # Prompts and persona scenarios
  upstream/               # Inherited ESC-Judge code, kept for reference
  transcripts/  reports/  # (gitignored)
README.md
CHANGELOG.md
```

## Requirements

- macOS or Linux with a llama.cpp build providing both `llama-bench` and `llama-server`
- GGUF model files in `models/`
- An API key for the Stage II seeker provider in `stage_2/.env` (never in the YAML configs)

Stage I's peak-RSS measurement uses `/usr/bin/time -l` and is skipped where unavailable; every other metric is portable.

## Attribution

Stage II is based on [ESC-Judge](https://github.com/navidmdn/ESC-Judge) by Navid Madani. The evaluation design — persona-grounded simulated help-seekers, judged over Hill's Exploration–Insight–Action dimensions — and the persona set in `stage_2/data/roles-v1.json` both come from that project. The implementation is independent: no ESC-Judge code is imported. Both projects are Apache 2.0.
