# Eval-Framework

An evaluation framework for selecting a local LLM configuration to run as an emotional support dialogue agent on a social robot.

Candidate configurations differ in model family, size, and quantization level. The framework measures each candidate on two axes at once:

- **Dialogue quality** — multi-turn conversations with a simulated help-seeker, scored by an LLM judge on Hill's Exploration–Insight–Action dimensions
- **Response latency** — time to first token, decode throughput, and estimated end-to-end turn latency including speech pipeline overhead

Both are needed to choose a configuration. The fastest candidate is not the most capable, and quality measured without latency says nothing about whether a model can hold a real-time conversation on the target hardware.

## Contents

- [Requirements](#requirements)
- [Setup](#setup)
- [Pipeline](#pipeline)
- [Configuration](#configuration)
- [Output format](#output-format)
- [Project structure](#project-structure)
- [Design notes](#design-notes)
- [Attribution](#attribution)

## Requirements

- Python 3.11+
- A llama.cpp build providing `llama-server`
- GGUF model files
- An API key for an OpenAI-compatible provider, used for the simulated seeker and the judge

## Setup

```bash
conda create -n esc-judge python=3.11 -y
conda activate esc-judge
pip install -r requirements.txt
```

Place GGUF files in `models/`.

API keys go in a `.env` file at the repository root. Variable names must match the `api_key_env` fields in `config.yaml`:

```
OPENAI_API_KEY=...
GEMINI_API_KEY=...
```

Only the keys referenced by the active configuration need to be present. Keys are never stored in the YAML.

## Pipeline

The four steps are run in order. Each is resumable: completed work is detected and skipped, so an interrupted run can be restarted without repeating or double-billing anything.

### 1. Generate conversations

```bash
python run_generation.py
```

Starts each candidate's `llama-server` in turn, runs every scenario and repetition, and writes structured JSON transcripts to `transcripts/{config_id}/`. Servers are started and stopped one at a time so candidates never compete for hardware.

### 2. Aggregate latency

```bash
python aggregate.py
```

Computes per-conversation and per-candidate latency statistics and writes `reports/per_conversation.csv` and `reports/per_candidate.csv`.

### 3. Score conversations

```bash
python judge.py
```

Scores every completed transcript 1–5 on each configured item and writes `judgments/{config_id}/`. One judge call is made per item: a single call scoring several behaviours together allows a strong showing on one to inflate the others.

Transcripts are rendered with role labels only. The judge never sees the model identity, path, or quantization level.

`--output_dir` and `--judge_model` override the configured values:

```bash
python judge.py --output_dir=judgments_run1
```

### 4. Aggregate scores

```bash
python aggregate_scores.py
```

Writes `reports/per_conversation_scores.csv`, `per_candidate_scores.csv`, `per_family_scores.csv`, `judge_cost.csv`, and `judge_failures.csv`, and prints the quality-versus-latency table.

Results are reported with standard errors and 95% confidence intervals. When adjacent candidates are separated by less than twice the standard error, the summary states that the ordering is not resolved by the data.

Passing a glob pools several judging runs, reducing each item to its median across runs:

```bash
python aggregate_scores.py --judgments="judgments_run*"
```

### Judge reliability (optional)

An LLM judge is not deterministic even at temperature 0. To measure how much a score varies between identical runs:

```bash
python judge.py --output_dir=judgments_run1
python judge.py --output_dir=judgments_run2
python judge.py --output_dir=judgments_run3
python reliability.py
```

`reliability.py` reports exact-agreement rate, within-item standard deviation, and ICC(1,1) per item, and shows how far candidate rankings shuffle between runs. Results are written to `reports/judge_reliability.csv` and `reports/judge_reliability_items.csv`.

Pointing it at directories judged by different models measures inter-rater agreement between judges instead.

## Configuration

All settings live in `config.yaml`.

### Candidates

Each entry defines one configuration under test:

```yaml
candidates:
  - config_id: "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    model_path: "models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    server_binary: "~/research/llama.cpp/build-metal/bin/llama-server"
    n_gpu_layers: 99
    n_ctx: 8192
    temperature: 0.7
    max_tokens: 512
    extra_args: ["-fa", "1"]
    port: 8080
```

`extra_args` passes backend-specific flags through to `llama-server`. Each candidate needs a unique port.

### Seeker

The simulated help-seeker. Any OpenAI-compatible provider works:

```yaml
seeker:
  model: "gpt-4o-mini"
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  temperature: 0.8
  max_tokens: 512
  template_file: "data/prompts/seeker_template.txt"
  pricing:
    input: 0.15
    output: 0.60
```

`pricing` is in USD per million tokens and drives cost reporting.

### Judge

```yaml
judge:
  model: "gemini-2.5-flash-lite"
  base_url: "https://generativelanguage.googleapis.com/v1beta/openai/"
  api_key_env: "GEMINI_API_KEY"
  temperature: 0.0
  max_tokens: 1024
  seed: null
  max_retries: 1
  output_dir: "judgments"
  pricing:
    input: 0.30
    output: 2.50
  items:
    - name: "exploration"
      dimension: "exploration"
      prompt_file: "data/prompts/judge_exploration.txt"
    - name: "insight"
      dimension: "insight"
      prompt_file: "data/prompts/judge_insight.txt"
    - name: "action"
      dimension: "action"
      prompt_file: "data/prompts/judge_action.txt"
```

Each item is one judge call, tagged with the dimension it rolls up into. A dimension's score is the unweighted mean of its items. Every dimension here has exactly one item, so the two coincide; the schema allows splitting a dimension into narrower behaviours without a code change.

Items are defined entirely by configuration: adding one requires a rubric file and an entry in this list.

An item may set `optional: true`, in which case the judge may answer `N/A` when the behaviour never arose in a conversation. The item is then dropped from that conversation's dimension average rather than scored 1, which would penalise a conversation for a behaviour it had no occasion to show.

`seed` should be set to `null` for providers whose OpenAI-compatible endpoint does not accept the parameter. Where it is unsupported, `temperature: 0.0` is the only determinism control available, and reproducibility should be characterised with `reliability.py` rather than assumed.

`max_retries` applies to unparseable responses. API errors are recorded rather than retried, and the affected judgment is re-attempted on the next run.

### Run parameters

- `scenarios_file` — persona scenarios, one JSON object per line
- `n_scenarios` — number of personas to use, `null` for all
- `n_turns` — conversation length
- `n_repetitions` — runs per scenario
- `pipeline_estimates` — STT and TTS latency, in seconds, used to compute end-to-end turn latency

### Switching providers

Change `model`, `base_url`, and `api_key_env` in the relevant section, and add the matching key to `.env`. The seeker and judge can use different providers.

## Output format

### Transcripts

Each conversation produces one JSON file containing:

- **Model provenance** — GGUF path, server binary, extra args, GPU layers, context size
- **Cold start** — timings for the warmup call issued after server startup
- **Transcript** — `[{turn_id, role, text}]`, with no metrics interleaved
- **`metrics.llm_calls`** — per supporter turn: token counts, `timing_ms` (ttft, decode, inference_total), `throughput`, and `cache` (tokens actually prefilled, tokens reused, hit ratio)
- **`metrics.seeker_calls`** — per seeker turn token counts, used for cost attribution
- **`metrics.pipeline`** — `stt_s + llm_inference_s + tts_s = end_to_end_latency_s` per supporter turn

Prefill throughput is computed from the tokens actually prefilled rather than the full context length. With prefix caching the two diverge sharply as a conversation grows, and using total prompt tokens measures cache hit rate rather than hardware speed.

### Judgments

One JSON file per conversation:

- **`judge`** — model, temperature, seed
- **`status`** — `complete` only if every item produced a parseable score or a valid `N/A`
- **`scores.{item}`** — score, `not_applicable`, `dimension`, reasoning, attempts, token counts, wall clock, error, and the raw response when parsing failed

Each record carries its own `dimension`, so aggregation rolls items up without re-reading the config the judgment was produced under.

A conversation is marked failed if any item fails, so all items are re-judged together rather than mixing scores from separate invocations.

## Project structure

```
adapters/
  local_llama.py          Candidate adapter, starts llama-server and talks over HTTP
  cloud.py                Cloud adapter for the seeker and judge
run_generation.py         Conversation generation
aggregate.py              Latency aggregation
judge.py                  Absolute per-item scoring
aggregate_scores.py       Score aggregation, cost, and failure reporting
reliability.py            Judge reliability measurement
config.yaml               Candidates, seeker, judge, run parameters
data/
  prompts/
    supporter_social_companion.txt
    seeker_template.txt
    judge_exploration.txt
    judge_insight.txt
    judge_action.txt
  roles-v1.json           Persona scenarios
models/                   GGUF files (gitignored)
transcripts/              Generated conversations (gitignored)
judgments/                Judge scores (gitignored)
reports/                  CSV output (gitignored)
```

## Design notes

**Absolute rather than pairwise scoring.** Pairwise comparison costs O(n²) in the number of candidates and produces a ranking rather than a measurement. Absolute scoring is linear and yields scores comparable across studies.

**One judge call per item.** Scoring several behaviours in a single call permits halo effects, where a strong showing on one raises the others. Separate calls cost more input tokens, since the transcript is sent once per item, and remove that coupling.

**Judge reliability is measured, not assumed.** Repeated judging of the same conversations gives ICC(1,1) of 0.92 for Insight and Action, and 0.59 for Exploration — the last with three quarters of conversations on a single scale point, meaning that dimension is consistent without discriminating well between candidates. Reported results should carry that figure, and an aggregate across all three dimensions should be read knowing one of them contributes little separation. `reliability.py` reproduces these numbers on any candidate set.

**Blinded judging.** Model identity is stripped from the rendered transcript. Style differences between model sizes remain visible and cannot be removed, which is a limitation of the method rather than an implementation gap.

**Seeker determinism, supporter variance.** The repetition index is passed as the seeker's seed, so candidates sharing a repetition number encounter identical seeker behaviour. The supporter is left unseeded, since variance in the model under test is the quantity being measured.

**Reported uncertainty.** Scenario-to-scenario variance dominates judge sampling variance by roughly a factor of five. Increasing the number of scenarios reduces uncertainty far more than repeated judging of the same conversations, and candidate means separated by less than twice their standard error should not be ranked.

## Attribution

This project is based on [ESC-Judge](https://github.com/navidmdn/ESC-Judge) by Navid Madani. The evaluation design — persona-grounded simulated help-seekers, judged over Hill's Exploration–Insight–Action dimensions — and the persona set in `data/roles-v1.json` both come from that project. The implementation is independent: no ESC-Judge code is imported. Both projects are Apache 2.0.

If you use this framework, please also cite the original work:

> ESC-Judge: A Framework for Comparing Emotional Support Conversational Agents — [navidmdn/ESC-Judge](https://github.com/navidmdn/ESC-Judge)

## License

Apache License 2.0. See [LICENSE](LICENSE).
