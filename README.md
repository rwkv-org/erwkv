<div align="center">

# erwkv

**Unified Agentic RL-Environment & Evaluation Library for RWKV — SkyRL-Gym, Structured Tool Calling & Multi-Backend Sandboxes**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Interface](https://img.shields.io/badge/Interface-SkyRL--Gym-00A8E8)](docs/architecture.md)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-54%20Selectors-F59E0B)](erwkv/envs/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)

</div>

---

**erwkv** is the unified RL-environment and evaluation library for **RWKV**, built on the **SkyRL-Gym** Gymnasium interface for **`trwkv`** RL training and standalone evaluation against **[irwkv](https://github.com/rwkv-org/irwkv)**. It natively unifies benchmark coverage across `lighteval`, `evalscope`, and `lm-evaluation-harness` around **Agentic CoT tool calling**, **first-class sandbox backends**, and **pinned train/test splits**.

Decoding parameters, token budgets, and model orchestration stay cleanly in downstream callers (`trwkv` and `erwkv.eval`) — erwkv Gyms handle prompt/tool templates, structured answer submission, isolated execution, and native verification underneath.

---

## Why erwkv?

Building RL environments and evaluation suites for RWKV usually splits work across separate evaluation harnesses, regex answer extractors, ad-hoc container wrappers, and test-only datasets. erwkv unifies these layers in one SkyRL-Gym codebase:

| Capability | **erwkv (Ours)** | **lighteval** | **evalscope** | **lm-evaluation-harness** |
| --- | --- | --- | --- | --- |
| **Benchmark Coverage** | **54 native selectors** (Knowledge, Reasoning, Long-Context, Math, Coding, SWE, Terminal, Agentic, IF) | Knowledge, Math, Coding, IF | Knowledge, Coding, SWE, Agentic | Knowledge, Reasoning, Multilingual, QA |
| **Interaction Paradigm** | **Agentic-first CoT** (`open_think` + `function_calling` structured tool submission) | Logprobs + regex extraction | Mixed chat / regex / harness wrappers | Logprobs + regex extraction |
| **RL Training Interface** | **Native SkyRL-Gym** (`Env` / `BaseTextEnv`, direct `trwkv` drop-in) | Eval-only | Eval-only | Eval-only |
| **Train + Eval Splits** | **Pinned train & validation/test Parquet** with cross-benchmark leak checks | Primarily eval splits | Primarily eval splits | Primarily eval splits |
| **Sandbox Backends** | **First-class registry** (`harbor`, `e2b`, `docker`, `modal`, `local`) with `env.close()` | Task-specific | Task-specific | Task-specific |
| **Gym / Caller Separation** | **Strict** (zero decoding params or token budgets inside Gyms) | Coupled to task config | Coupled to task config | Coupled to task config |
| **Native Verification** | **Bounded subprocess `math-verify`** (5s wall + `RLIMIT_AS`), native IFEval/IFBench, SQLite & test verifiers | Regex + external verifiers | Mixed | Regex + task scripts |

### Key Highlights

- **Agentic-First, CoT-Only Protocol**: Every benchmark — from multiple-choice (`submit_choice`) and math (`submit_answer`) to coding (`submit_code`), instruction following (`submit_response`), and workspace repair (`submit_workspace`) — grades structured tool-call arguments emitted under RWKV `function_calling` + `open_think`. Missing, malformed, or truncated tool calls score `0.0` with no heuristic prose fallback.
- **Native SkyRL-Gym Compliance**: Every benchmark lives in its own package under `erwkv/envs/<benchmark>/`, inherits from `BaseTextEnv`, and plugs directly into `trwkv` via `erwkv.trwkv.register_with_trwkv(...)` using canonical SkyRL Parquet records (`data_source`, `prompt`, `env_class`, `reward_spec`, `extra_info`).
- **Pinned Train & Eval Splits**: Dataset builders under `data/` pin upstream Hugging Face / Git revisions, export both training and evaluation splits wherever upstream provides them, and enforce cross-benchmark prompt-hash and task-ID leak checks.
- **First-Class Execution Sandboxes**: Coding, SWE, terminal, and agentic environments select `harbor`, `e2b`, `docker`, `modal`, or `local` through `env_config["sandbox"]` and release all container/VM resources deterministically in `env.close()`.
- **Strict Gym vs. Generator Separation**: Gym environments never own `temperature`, `top_p`, `top_k`, penalties, `stop`, or output token budgets. Callers configure RL rollout sampling (`temp=1.0, top_p=1.0, top_k=-1`) or CoT evaluation sampling (`temp=0.96, top_p=0.90, top_k=-1`) and completion budgets (`4096` / `24576`) independently.

---

## Architecture at a Glance

```mermaid
flowchart LR
    Data["Pinned Datasets<br/>(Train + Eval Parquet)"] --> Caller["Callers<br/>(trwkv RL / erwkv.eval)"]
    Caller <-->|"init / metadata / step / close"| Gym["Registered Gym<br/>(BaseTextEnv + AgenticTextEnv)"]
    Gym --> Proto["RWKV Tool Protocol<br/>(open_think + function_calling)"]
    Proto --> Tools["ToolGroup & Parser<br/>(Intermediate + Final Tools)"]
    Tools <--> Sandbox["Sandbox Registry<br/>(Harbor / E2B / Docker / Modal / Local)"]
    Tools --> Grader["Native Verifiers<br/>(Bounded Math / IFEval / SQL / Tests)"]
    Sandbox --> Grader
    Grader --> Metrics["Rewards & Aggregated Metrics"]
```

---

## Benchmark Coverage

erwkv registers **54 native selectors** across six domains (see [Benchmark index](erwkv/envs/README.md) and [Dataset preparation](data/README.md) for pinned revisions and splits):

| Domain | Count | Registered Selectors | Final Submission / Verifier |
| --- | ---: | --- | --- |
| **Knowledge** | 16 | `mmlu`, `mmlu_pro`, `mmlu_redux_2`, `gpqa:diamond`, `gpqa:main`, `arc:challenge`, `arc:easy`, `agieval`, `truthfulqa:mc`, `openbookqa`, `ceval_zho_mcf`, `med_qa`, `med_mcqa`, `boolq`, `belebele`, `bbq` | `submit_choice` (exact option letter; BBQ bias & accuracy metrics) |
| **Reasoning & Long-Context** | 9 | `hellaswag`, `bigbench_hard`, `winogrande`, `commonsenseqa`, `anli`, `xcopa`, `drop`, `babilong`, `babilong:longctx` | `submit_choice` / `submit_answer` / `submit_spans` (numeric-aware F1 & EM) |
| **Maths** | 11 | `gsm8k`, `gsm_plus`, `asdiv`, `mathqa`, `arithmetic`, `math_500`, `math`, `aime24`, `aime25`, `aimo_progress_prize_1`, `olympiad_bench` | `submit_answer` / `submit_choice` (5s `RLIMIT_AS` subprocess `math-verify`) |
| **Coding & Data Science** | 7 | `lcb:codegeneration`, `humaneval`, `mbpp`, `humanevalplus`, `mbppplus`, `bigcodebench`, `ds1000` | `submit_code` (sandboxed upstream test suites & pinned Docker images) |
| **Agentic, SWE & Terminal** | 8 | `agentdojo`, `bfcl`, `bird_sql`, `r2egym`, `swe_bench`, `tau_bench`, `terminal_bench`, `tool_bench` | Multi-turn domain/workspace tools + `submit_workspace` / `submit_calls` / `submit_answer` / `submit_response` |
| **Instruction Following** | 3 | `ifeval`, `ifbench_test`, `ifbench_multiturn` | `submit_response` (native constraint verification) |

---

## Requirements & Installation

### Requirements

- **Linux** with **Python 3.10+** (**Python 3.12+** required for the `harbor` extra) and **[uv](https://docs.astral.sh/uv/)**
- Optional sandbox runtimes / credentials as needed: local Docker daemon (`docker`), `E2B_API_KEY` (`e2b`), Modal credentials (`modal`), or Harbor provider credentials (`harbor`)
- `RWKV_INFERENCE_API_KEY` when running standalone evaluations against an `irwkv` HTTP endpoint

### Development Install (`uv`)

```bash
git clone https://github.com/rwkv-org/erwkv.git
cd erwkv

# Core, dev tools, and dataset builders
uv sync --extra dev --extra data

# Optional: install all first-class sandbox backends (requires Python 3.12+ for harbor)
uv sync --extra dev --extra data --extra sandboxes
```

For live instruction-following evaluation (`ifeval`, `ifbench_test`, `ifbench_multiturn`), install the `instruction` extra and download the required NLTK resources:

```bash
uv run --isolated --extra instruction -m nltk.downloader \
  punkt_tab stopwords averaged_perceptron_tagger_eng
```

> Gym environments under `erwkv/envs/` never set decoding parameters or output token budgets. Configure sampling and completion budgets in your `trwkv` generator config or in `erwkv/eval/configs.py`.

---

## Quickstart

### 1. Run a Registered Gym Episode

```python
from erwkv import make

extras = {
    "reward_spec": {"method": "rule", "ground_truth": "4"},
    "extra_info": {"split": "test"},
}

with make("gsm8k", extras=extras) as env:
    prompt, metadata = env.init([{"role": "user", "content": "What is 2 + 2?"}])
    action = (
        "<think>Add the numbers.</think>\n"
        "**Tool Call:**\n"
        '```json\n{"name":"submit_answer","arguments":{"answer":"4"}}\n```'
    )
    env.set_generation_metadata(
        action=action, ended_eod=True, truncated=False, stop_reason="stop"
    )
    step = env.step(action)
    print(step["reward"], step["done"])  # 1.0 True
```

### 2. Execute Code in a First-Class Sandbox

```python
from erwkv.sandboxes import SandboxConfig, make_sandbox

config = SandboxConfig(
    backend="docker",
    image="python:3.12-slim",
    memory_mb=512,
    timeout_sec=15,
)

with make_sandbox(config.backend, config=config) as sandbox:
    sandbox.write_file("main.py", "print(6 * 7)")
    result = sandbox.exec("python3 main.py")
    assert result.stdout == "42\n"
```

### 3. Prepare Pinned Splits & Run Standalone Evaluation

```bash
# Export pinned SkyRL Parquet train/test splits
uv run --isolated --extra data data/prepare.py gsm8k --output outputs/prepared/gsm8k

# Run a 10-question smoke evaluation against irwkv (requires RWKV_INFERENCE_API_KEY)
uv run --isolated -m erwkv.eval.runner \
  --data-root outputs/prepared \
  --output-dir results/smoke \
  --benchmark gsm8k --split test --limit 10 \
  --model rwkv7-g1l-1.5b --model rwkv7-g1l-2.9b \
  > /tmp/results_erwkv_smoke.log 2>&1
```

### 4. Register Environments with `trwkv` for RL Training

```python
from erwkv.trwkv import register_with_trwkv

# Register erwkv selectors in each TRWKV trainer/generator worker process
register_with_trwkv("gsm8k", replace=True)
```

Launch from a `trwkv` checkout using `examples/trwkv_train.py` with RL rollout sampling (`temperature=1.0`, `top_p=1.0`, `top_k=-1`) and CoT eval sampling (`temperature=0.96`, `top_p=0.90`, `top_k=-1`). See [TRWKV integration](docs/trwkv_integration.md) for the full recipe.

---

## Choosing a Sandbox Backend

| Backend | Best For | Prerequisites | Isolation & Lifecycle |
| --- | --- | --- | --- |
| **`local`** | Hermetic unit tests & trusted replays | Linux with `prlimit` | Host filesystem/network; `RLIMIT_AS` memory cap + process-group wall timeout |
| **`docker`** | Local coding, DS-1000, BigCodeBench, SWE & terminal tasks | `uv sync --extra docker`, local Docker daemon | Per-episode container, optional `network_enabled=false`, torn down in `close()` |
| **`e2b`** | Cloud microVM code execution & remote agent templates | `uv sync --extra e2b`, `E2B_API_KEY` | Isolated cloud microVM per episode; template & VM lifetime via `backend_kwargs` |
| **`modal`** | Elastic serverless container sandboxes | `uv sync --extra modal`, Modal credentials | Isolated Modal container per episode; app name & timeout via `backend_kwargs` |
| **`harbor`** | Multi-turn Harbor trials & verifiers (`terminal_bench`, `swe_bench`, `r2egym`) | Python 3.12+, `uv sync --extra harbor`, provider credentials | Manages `docker` / `e2b` / `daytona` / `modal` trial environments and `run_verifier()` |

---

## Running Tests

```bash
uv run --isolated --extra dev pytest -q tests/ > /tmp/results_erwkv_tests.log 2>&1
```

---

## Documentation

| Document | Audience | Contents |
| --- | --- | --- |
| [Benchmark index](erwkv/envs/README.md) | Users | All 54 registered selectors, Gym packages, and data builder status |
| [Dataset preparation](data/README.md) | Users & RL Engineers | Pinned upstream revisions, train/eval splits, leak checks, and SkyRL Parquet schema |
| [Architecture](docs/architecture.md) | Integrators | Gym vs. caller boundary, `BaseTextEnv` lifecycle, and component ownership |
| [Agentic tool protocol](docs/agentic_tool_protocol.md) | Integrators | `open_think` + `**Tool Call:**` wire format, tool schemas, and failure classification |
| [Sandbox backends](docs/sandboxes.md) | Infrastructure & Eval | `docker`, `e2b`, `modal`, `harbor`, `local` configuration and task staging recipes |
| [TRWKV integration](docs/trwkv_integration.md) | RL Engineers | Registering erwkv Gyms in `trwkv` workers and launching multi-turn RL rollouts |
| [Benchmark onboarding](docs/benchmark_onboarding.md) | Contributors | Mandatory onboarding checklist for adding or updating a benchmark Gym |
| [Evaluation runbook](docs/evaluation_runbook.md) | Eval Operators | Running, resuming, inspecting trajectories, and uploading scores |

---

## Acknowledgements & License

- RWKV-7 architecture, inference, and kernel ecosystem: [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM), [BlinkDL/Albatross](https://github.com/BlinkDL/Albatross), [rwkv-org/irwkv](https://github.com/rwkv-org/irwkv), [rwkv-rs/FlashRWKV2](https://github.com/rwkv-rs/FlashRWKV2), [rwkv-rs/transformers-rwkv](https://github.com/rwkv-rs/transformers-rwkv)
- RL environment interface & sandbox orchestration: [NovaSky-AI/SkyRL](https://github.com/NovaSky-AI/SkyRL), [Harbor](https://harborframework.com/), [E2B](https://e2b.dev/)
- Reference benchmark ecosystems: `lighteval`, `evalscope`, and `lm-evaluation-harness`

erwkv is distributed under the **MIT License**. The vendored IFEval and IFBench rule libraries retain their upstream [Apache 2.0 License](LICENSE-APACHE).
