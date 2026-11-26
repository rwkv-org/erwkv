# eRWKV

```python
from erwkv import make

extras = {"reward_spec": {"method": "rule", "ground_truth": "4"}, "extra_info": {"split": "test"}}
with make("gsm8k", extras=extras) as env:
    prompt, metadata = env.init([{"role": "user", "content": "What is 2 + 2?"}])
    action = '<think>Add the numbers.</think>\n**Tool Call:**\n```json\n{"name":"submit_answer","arguments":{"answer":"4"}}\n```'
    env.set_generation_metadata(action=action, ended_eod=True, truncated=False, stop_reason="stop")
    print(env.step(action)["reward"])  # 1.0
```

eRWKV provides SkyRL-Gym environments for `trwkv` training and standalone RWKV evaluation. Environments expose structured answer tools through `function_calling` and `open_think`. Training callers and the standalone runner configure decoding independently of the Gym.

```bash
timeout 120s uv sync --extra dev --extra data
timeout 120s uv sync --extra dev --extra data --extra harbor --extra e2b --extra docker --extra modal
timeout 30s uv run --isolated --extra dev pytest -q tests/ > /tmp/results_erwkv_tests.log 2>&1
```

For live instruction-following evaluation, install the `instruction` extra and prepare the NLTK resources before running the grader.

```bash
timeout 120s uv run --isolated --extra instruction -m nltk.downloader punkt_tab stopwords averaged_perceptron_tagger_eng
```

The IFEval and IFBench rule libraries retain their upstream Apache 2.0 license. [License](LICENSE-APACHE)

| Task | Guide |
| --- | --- |
| Pick a benchmark with a native Gym and data builder | [Benchmark index](erwkv/envs/README.md) |
| Prepare pinned training or evaluation splits | [Dataset preparation](data/README.md) |
| Understand the Gym and generator interfaces | [Architecture](docs/architecture.md) |
| Validate a tool call or a failure classification | [Tool protocol](docs/agentic_tool_protocol.md) |
| Choose and configure an execution backend | [Sandboxes](docs/sandboxes.md) |
| Register eRWKV Gym environments for RL | [TRWKV integration](docs/trwkv_integration.md) |
| Migrate and verify a benchmark | [Benchmark onboarding](docs/benchmark_onboarding.md) |
| Run, resume, and review standalone scores | [Evaluation runbook](docs/evaluation_runbook.md) |
