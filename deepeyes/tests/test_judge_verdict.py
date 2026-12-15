"""Exercise the DeepEyes reward with a local judge stub."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module")
def scorer():
    recipe = runpy.run_path(str(Path(__file__).parents[1] / "deepeyes.py"))
    with patch.dict("os.environ", {"LLM_AS_A_JUDGE_BASE": "http://localhost/v1", "LLM_AS_A_JUDGE_MODEL": "test"}):
        with patch("requests.post") as post:
            post.return_value.status_code = 200
            yield recipe["compute_score"], post


@pytest.mark.parametrize("use_tool", [False, True])
@pytest.mark.parametrize(
    ("verdict", "correct"),
    [
        ("CORRECT", True),
        ("  correct\n", True),
        ("INCORRECT", False),
        ("INCORRECT. The correct answer is 4.", False),
        ("Not correct", False),
        ("CORRECT\nINCORRECT", False),
        ("", False),
    ],
)
def test_judge_verdict(scorer, verdict, correct, use_tool):
    compute_score, post = scorer
    post.return_value.json.return_value = {"choices": [{"message": {"content": verdict}}]}
    prefix = "<tool_call>{}</tool_call><tool_response>ok</tool_response>" if use_tool else ""
    score = compute_score("test", prefix + "<answer>4</answer>", "4", {"question": "2 + 2?"})
    expected = 2.0 if use_tool else 0.8
    assert score["acc"] == float(correct)
    assert score["score"] == pytest.approx(expected if correct else 0.0)
