# DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning

## Release 02 · Qwen3.5-9B on 8 Ascend 910B devices

Use the matching [verl release](https://github.com/archted/verl/tree/qwen35_release).
Run from the verl root with this checkout at `recipe/`. The training launcher
also detects a checkout nested at `recipe/verl-recipe/`. For that layout use
`recipe/verl-recipe/deepeyes` as the script directory and expose the checkout
as Python package `recipe` during standalone data preparation.

```bash
export MODEL_PATH="$HOME/models/Qwen3.5-9B"
export DATASET_DIR="$HOME/data/deepeyes"
export LLM_AS_A_JUDGE_BASE="http://localhost:8075/v1"  # replace with your judge endpoint
export LLM_AS_A_JUDGE_MODEL="qwen3.5-27b-basemodel"
D="$PWD/recipe/deepeyes"

# Skip preparation if the two filtered parquet files already exist.
python3 "$D/scripts/prepare_data.py" --output-dir "$DATASET_DIR"
python3 "$D/scripts/prefilter_deepeyes.py" --model "$MODEL_PATH" --data-dir "$DATASET_DIR" \
    --tool-config "$D/configs/image_zoom_in_910b.yaml" --workers 96
SMOKE=1 bash "$D/run_deepeyes_grpo_910b.sh"
bash "$D/run_deepeyes_grpo_910b.sh"
```

This profile reads `{train,val}.filtered_8192.parquet` and disables online
filtering. Use the original files for exact sample selection. The optional
`--vstar-only` flag changes the split. The archived full run resumed from
`global_step_20`. Set `RESUME_FROM_PATH` to a compatible checkpoint directory
to resume. Without it the launcher uses the trainer's default resume policy.

The full profile uses batch/mini-batch 64, micro-batch 1, eight rollouts,
TP 2, 0.55 rollout memory, prompt/response limits 8192/16384 and one epoch.
It enables FSDP2 offload (override with `OFFLOAD=0`), actor compile flag,
rollout correction bypass and low-variance KL loss at 0.001. It saves every
5 steps and validates every 80. The smoke profile runs one step at batch 8.
Set `VERL_ZERO_VAR_ABORT_STEPS=0` to disable the V1 guard (default here 5).

The 910B schema uses `image_zoom_in_rel_tool`. Live crop success is recorded
by the tool in AgentLoop metadata. A failed attempt earns no tool bonus.
Archived text-only evaluation recognizes the success response inside a tool
response block. Judge output is capped at 16 tokens and must match a complete
verdict. Answers of at least 1000 characters skip the judge. The V1 guard,
structured success signal and strict verdict check differ from the historical
run. This is a reproduction profile, not a claim of identical checkpoints.
## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the upstream repository, install mode (rolling `main`, pinned release tag, or pinned git commit), and copy-pastable `pip` / `git` instructions where they exist.


This directory contains the implementation for reproducing the DeepEyes paper within the verl framework, supporting multi-turn visual tool calls. This implementation is based on the original [DeepEyes paper](https://arxiv.org/abs/2505.14362) and its [official implementation](https://github.com/Visual-Agent/DeepEyes), integrated with the multi-modal and multi-turn capabilities of the verl framework.

Two model families are supported:

| Model | Config | Entry script | Backend |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B (original recipe) | `configs/deepeyes_multiturn_grpo.yaml` | `run_deepeyes_grpo.sh` | SGLang (GPU) |
| Qwen3.5-4B | `configs/deepeyes_multiturn_grpo_qwen3_5.yaml` | `run_deepeyes_grpo_qwen3_5_4b.sh` | vLLM-Ascend (NPU) |
| Qwen3.5-9B | `configs/deepeyes_multiturn_grpo_qwen3_5.yaml` | `run_deepeyes_grpo_qwen3_5_9b.sh` | vLLM-Ascend (NPU) |

## Qwen3.5-4B / Qwen3.5-9B on Ascend NPU

Requirements: CANN 8.5.2+, torch/torch_npu 2.9.0, vllm 0.18.0, vllm-ascend 0.18.0,
transformers `cc7ab9be` (contains `qwen3_5`). Installation, data preparation, judge
setup and troubleshooting are documented in [`QWEN3_5_NPU_RUNBOOK.md`](QWEN3_5_NPU_RUNBOOK.md).

```bash
huggingface-cli download Qwen/Qwen3.5-4B --local-dir ~/models/Qwen3.5-4B
huggingface-cli download Qwen/Qwen3.5-9B --local-dir ~/models/Qwen3.5-9B
python3 recipe/deepeyes/scripts/prepare_data.py --output-dir ~/data/deepeyes

# A judge server must be running; see the runbook.
LLM_AS_A_JUDGE_BASE=http://127.0.0.1:18901/v1 \
MODEL_PATH=~/models/Qwen3.5-4B \
bash recipe/deepeyes/run_deepeyes_grpo_qwen3_5_4b.sh
```

Differences from the Qwen2.5-VL recipe:

| Topic | Qwen2.5-VL | Qwen3.5 |
| --- | --- | --- |
| Chat template | custom ChatML in the YAML | model's native template |
| Tool call format | JSON | XML `<function=...><parameter=...>` |
| Tool parser | `hermes` | `multi_turn.format=qwen3_coder` |
| Thinking | model emits `<think>...</think>` | template injects `<think>`, so the dataset removes the duplicated instruction |
| Dataset class | `CustomRLHFDataset` | `CustomRLHFDatasetQwen35` |
| Rollout engine | SGLang | vLLM-Ascend |
| Training engine | FSDP | FSDP2, `use_remove_padding=False` |

## Reproducing the Experiment

> **Note on the 'Chart' Dataset:**
> 
> The provided preprocessing script intentionally excludes `data_v0.8_visual_toolbox_v2.parquet`, which contains the 'Chart' data. This subset consists of very high-resolution images, often resembling large figures composed of multiple sub-plots, much like those found in academic papers.
>
> Consequently, even after using the zoom-in tool, the resulting cropped images remain large. This poses a significant risk of causing Out-of-Memory (OOM) errors, which can abruptly terminate the training process. 
> 
> **We strongly recommend against training on the 'Chart' dataset on a single node.**

> **Note on the 'thinklite' Dataset:**
> Many images in the `thinklite` dataset have a very low resolution, with either a height or width below 28 pixels. This fails to meet the minimum input size required by the Qwen-2.5VL image processor and would cause errors during data loading.
>
> To mitigate this, we upscale these low-resolution images to satisfy the processor's requirements. However, please be aware that because the original resolution is low, subsequent `crop` operations by the zoom-in tool might frequently trigger exceptions, which could in turn affect the model's tool-use performance.

First, launch an inference service to act as a judge for reward calculation. You can use the following script as a reference:

```bash
python -m sglang.launch_server --model-path /path/to/Qwen2.5-72B-Instruct \
    --port 18901 \
    --tp-size 8 \
    --context-length 32768 \
    --trust-remote-code \
    --log-requests false
```

Next, you can start the training:

```bash
bash recipe/deepeyes/run_deepeyes_grpo.sh
```

## Normalized bounding boxes

The default zoom tool uses pixel coordinates. For models and prompts that use a
0–1000 coordinate grid, select `configs/image_zoom_in_rel_tool_config.yaml`:

```bash
TOOL_CONFIG_PATH=/absolute/path/to/recipe/deepeyes/configs/image_zoom_in_rel_tool_config.yaml \
    bash recipe/deepeyes/run_deepeyes_grpo.sh
```

The Qwen3.5 4B and 9B launchers accept the same environment variable.
Fill in the example launcher's model/data paths and training settings as usual.
For a custom launcher, set `actor_rollout_ref.rollout.multi_turn.tool_config_path`
to this config, and use the same config for dataset-side tool schemas, if configured.
The public function name remains `image_zoom_in_tool`.

The tool scales x coordinates by width/1000 and y coordinates by height/1000,
using the image dimensions **after the recipe tool loads the image without resizing**.
For a loaded image of 2000×1000, `[250, 250, 750, 750]` selects pixels
`[500, 250, 1500, 750]`, giving a 1000×500 crop instead of the 500×500 pixel crop.
Coordinates are clamped to `[0, 1000]`; crop validation, minimum-size handling,
and responses follow the existing `ImageZoomInTool`.

CPU tests require the matching [verl qwen35 branch](https://github.com/archted/verl/tree/qwen35), `pytest`, and
`pytest-asyncio`, with this repository available as `recipe`:

```bash
python -m pytest -q recipe/deepeyes/tests/test_relative_zoom_tool.py
```

## Performance

See [Comment](https://github.com/volcengine/verl/pull/2398#issuecomment-3157142856) for more details.

Note: AgentLoop does not directly record num_tool_calls, but records num_turns. In our scenario, you can calculate the number of tool calls by num_tool_calls = num_turns / 2 - 1.

## References and Acknowledgements

- [DeepEyes Paper](https://arxiv.org/abs/2505.14362)
- [DeepEyes Official Implementation](https://github.com/Visual-Agent/DeepEyes)

---
If you need further details for reproduction or encounter any issues, feel free to open an issue or contact the maintainers. 
