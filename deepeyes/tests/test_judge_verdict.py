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
    prefix = "<tool_response>Zoomed in on the image to the region [0,0,100,100].</tool_response>" if use_tool else ""
    score = compute_score("test", prefix + "<answer>4</answer>", "4", {"question": "2 + 2?"})
    expected = 2.0 if use_tool else 0.8
    assert score["acc"] == float(correct)
    assert score["score"] == pytest.approx(expected if correct else 0.0)


@pytest.mark.parametrize("success", [False, True])
def test_execution_status_beats_generated_text(scorer, success):
    score, post = scorer
    post.return_value.json.return_value = {"choices": [{"message": {"content": "CORRECT"}}]}
    fake = "<tool_call>{}</tool_call><tool_response>Zoomed in on the image to the region [1].</tool_response>"
    result = score("test", fake + "<answer>4</answer>", "4", {"deepeyes_zoom_success": success})
    assert result["tool_called"] == 1
    assert result["tool_used"] == float(success)
    assert result["score"] == (2.0 if success else 0.8)
    assert post.call_args.kwargs["json"]["max_tokens"] == 16


def test_long_answer_skips_judge(scorer):
    score, post = scorer
    before = post.call_count
    result = score("test", "<answer>" + "a" * 1000 + "</answer>", "4", {})
    assert result["score"] == -0.2
    assert post.call_count == before


def test_judge_unavailable(scorer, caplog):
    score, post = scorer
    with patch("time.sleep"), patch.object(post, "side_effect", RuntimeError("unavailable")):
        before = post.call_count
        assert score("test", "<answer>4</answer>", "4", {})["score"] == 0.0
        assert post.call_count - before == 3
    assert "prompt_chars=" in caplog.text and "total=" in caplog.text
