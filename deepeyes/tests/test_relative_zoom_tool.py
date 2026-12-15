# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from recipe.deepeyes.tools.image_zoom_in_tool_rel import ImageZoomInToolRelative

from verl.experimental.agent_loop.tools.tool_registry import initialize_tools_from_config

RECIPE = Path(__file__).resolve().parents[1]


@pytest.fixture
def tool():
    tools = initialize_tools_from_config(str(RECIPE / "configs/image_zoom_in_rel_tool_config.yaml"))
    assert len(tools) == 1
    assert isinstance(tools[0], ImageZoomInToolRelative)
    return tools[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,bbox,pixel_box",
    [
        ((2000, 1000), [250, 250, 750, 750], (500, 250, 1500, 750)),
        ((400, 200), [250, 250, 750, 750], (100, 50, 300, 150)),
        ((1000, 1000), [250, 250, 750, 750], (250, 250, 750, 750)),
        ((2000, 1200), [0, 0, 1000, 1000], (0, 0, 2000, 1200)),
        ((400, 200), [-100, -200, 1200, 1100], (0, 0, 400, 200)),
        pytest.param((400, 200), [-(10**399), 250, 10**399, 750], (0, 50, 400, 150), id="400-digit-integers"),
        ((500, 300), [125.5, 125.5, 875.5, 875.5], (62.75, 37.65, 437.75, 262.65)),
    ],
)
async def test_crop_matches_source_region(tool, size, bbox, pixel_box):
    image = Image.new("RGB", size, "black")
    image.paste("red", tuple(round(value) for value in pixel_box))
    instance, _ = await tool.create(image=image)
    response, reward, metrics = await tool.execute(instance, {"bbox_2d": bbox})
    assert metrics["success"] is True
    assert reward == 0.0
    expected = image.crop(pixel_box)
    assert response.image[0].size == expected.size
    assert response.image[0].tobytes() == expected.tobytes()
    await tool.release(instance)


@pytest.mark.asyncio
async def test_small_crop_is_enlarged_within_image(tool):
    instance, _ = await tool.create(image=Image.new("RGB", (400, 200)))
    response, _, metrics = await tool.execute(instance, {"bbox_2d": [0, 0, 10, 10]})
    assert metrics["success"] is True
    width, height = response.image[0].size
    assert min(width, height) >= 28
    assert width <= 400 and height <= 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bbox",
    [
        None,
        [],
        [0, 0, 1000],
        "0,0,1000,1000",
        [1, 1, 1, 100],
        [500, 0, 100, 1000],
        [0, 0, float("nan"), 1000],
        [0, 0, float("inf"), 1000],
        [False, 0, 1000, 1000],
        ["0", 0, 1000, 1000],
        [0, 0, 1, 1000],
    ],
)
async def test_invalid_bbox_returns_error_without_image(tool, bbox):
    instance, _ = await tool.create(image=Image.new("RGB", (400, 200)))
    response, reward, metrics = await tool.execute(instance, {"bbox_2d": bbox})
    assert metrics["success"] is False
    assert reward < 0
    assert response.image is None
    assert response.text.startswith("Error")


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["pil", "path"])
async def test_crop_uses_source_dimensions(tool, tmp_path, source):
    image = Image.new("RGB", (513, 257), "black")
    image.paste("red", (128, 64, 385, 193))
    image_input = image
    if source == "path":
        image_path = tmp_path / "source.png"
        image.save(image_path)
        image_input = str(image_path)
    width, height = image.size
    expected = image.crop((width / 4, height / 4, width * 3 / 4, height * 3 / 4))

    instance, _ = await tool.create(create_kwargs={"image": image_input})
    response, _, metrics = await tool.execute(instance, {"bbox_2d": [250, 250, 750, 750]})
    assert metrics["success"] is True
    assert response.image[0].size == expected.size
    assert response.image[0].tobytes() == expected.tobytes()
    await tool.release(instance)


@pytest.mark.parametrize("relative", [False, True])
def test_launcher_selects_config_without_starting_training(tmp_path, relative):
    shutil.copytree(RECIPE / "configs", tmp_path / "recipe/deepeyes/configs")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "arguments.json"
    # Replace only the launched Python command; the real launcher still expands its arguments.
    command = bin_dir / "python3"
    command.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['ZOOM_TEST_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    command.chmod(0o755)
    (tmp_path / "logs").mkdir()
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], ZOOM_TEST_ARGS=str(capture))
    env.pop("TOOL_CONFIG_PATH", None)
    selected = "recipe/deepeyes/configs/image_zoom_in_tool_config.yaml"
    if relative:
        selected = str(RECIPE / "configs/image_zoom_in_rel_tool_config.yaml")
        env["TOOL_CONFIG_PATH"] = selected
    subprocess.run(
        ["bash", str(RECIPE / "run_deepeyes_grpo.sh")], cwd=tmp_path, env=env, check=True, capture_output=True
    )
    args = json.loads(capture.read_text())
    assert f"actor_rollout_ref.rollout.multi_turn.tool_config_path={selected}" in args
    assert (tmp_path / selected).is_file()


@pytest.mark.asyncio
async def test_existing_pixel_config_keeps_pixel_semantics(tool):
    absolute_tool = initialize_tools_from_config(str(RECIPE / "configs/image_zoom_in_tool_config.yaml"))[0]
    assert absolute_tool.name == tool.name == "image_zoom_in_tool"
    image = Image.new("RGB", (2000, 1000))
    absolute_instance, _ = await absolute_tool.create(image=image)
    relative_instance, _ = await tool.create(image=image)
    parameters = {"bbox_2d": [250, 250, 750, 750]}
    absolute_response, _, absolute_metrics = await absolute_tool.execute(absolute_instance, parameters)
    relative_response, _, relative_metrics = await tool.execute(relative_instance, parameters)
    assert absolute_metrics["success"] is relative_metrics["success"] is True
    assert absolute_response.image[0].size == (500, 500)
    assert relative_response.image[0].size == (1000, 500)
    await absolute_tool.release(absolute_instance)
    await tool.release(relative_instance)


@pytest.mark.asyncio
async def test_910b_tool_records_success_on_the_trajectory():
    from types import SimpleNamespace

    zoom = initialize_tools_from_config(str(RECIPE / "configs/image_zoom_in_910b.yaml"))[0]
    assert zoom.name == "image_zoom_in_rel_tool"
    agent = SimpleNamespace(extra_fields={})
    instance, _ = await zoom.create(image=Image.new("RGB", (400, 200)))
    await zoom.execute(instance, {"bbox_2d": []}, agent_data=agent)
    assert not agent.extra_fields
    response, _, _ = await zoom.execute(instance, {"bbox_2d": [250, 250, 750, 750]}, agent_data=agent)
    assert agent.extra_fields["deepeyes_zoom_success"]
    assert response.image[0].size == (200, 100)
    assert "(relative:" in response.text
    await zoom.release(instance)


@pytest.mark.parametrize("smoke", [False, True])
def test_910b_launcher(tmp_path, smoke):
    root = tmp_path / "checkout"
    recipe = root / "recipe" / "verl-recipe" / "deepeyes"
    shutil.copytree(RECIPE / "configs", recipe / "configs")
    for script in RECIPE.glob("run_deepeyes*.sh"):
        shutil.copy(script, recipe)
    (root / "verl/trainer").mkdir(parents=True)
    (root / "verl/trainer/main_ppo.py").touch()
    for split in ("train", "val"):
        (tmp_path / f"{split}.filtered_8192.parquet").touch()
    launcher = tmp_path / "trainer"
    launcher.write_text(
        '#!/bin/bash\n'
        'if [[ "$1" == -c ]]; then exit 0; fi\n'
        'test -f "${PYTHONPATH%%:*}/recipe/deepeyes/configs/image_zoom_in_910b.yaml" || exit 23\n'
        'printf "%s\\n" "$@" > "$CAPTURE"\nexit 17\n'
    )
    launcher.chmod(0o755)
    capture = tmp_path / "args"
    env = dict(
        PATH=os.environ["PATH"], HOME=str(tmp_path), PYTHON=str(launcher), CAPTURE=str(capture),
        MODEL_PATH=str(tmp_path), DATASET_DIR=str(tmp_path), SMOKE=str(int(smoke)),
        LLM_AS_A_JUDGE_BASE="http://localhost:8080/v1",
    )
    result = subprocess.run(["bash", str(recipe / "run_deepeyes_grpo_910b.sh")], env=env, capture_output=True)
    assert result.returncode == 17
    args = dict(x.split("=", 1) for x in capture.read_text().splitlines() if "=" in x)
    assert args["data.train_batch_size"] == ("8" if smoke else "64")
    assert args["trainer.save_freq"] == ("1" if smoke else "5")
    assert args["data.filter_overlong_prompts"] == "False"
    assert args["actor_rollout_ref.actor.kl_loss_coef"] == "0.001"
    assert args["data.tool_config_path"] == args["actor_rollout_ref.rollout.multi_turn.tool_config_path"]
    assert ("trainer.total_training_steps" in args) == smoke
