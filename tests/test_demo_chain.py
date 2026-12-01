import os

os.environ["DEMO"] = "1"

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from pipeline.chain import build_chain  # noqa: E402
from pipeline.schemas import Review, ToolCall, ToolPlan  # noqa: E402
from pipeline.tools import execute_plan  # noqa: E402

REQUEST = "Статья про декомпозицию промптов для junior-разработчиков"


def test_chain_end_to_end():
    stats: dict = {}
    state = build_chain(stats=stats).invoke({"request": REQUEST})
    out = state["output"]

    assert state["brief"].target_words >= 150            # звено 1: валидное ТЗ
    assert state["plan"].calls                           # звено 2: инструменты выбраны
    assert state["observations"]                         # звено 2б: исполнены
    assert "##" in state["draft"]                        # звено 3: Markdown
    assert state["review"].verdict == "revise"           # звено 4: критик нашёл проблемы
    assert out["revisions"] == 1
    assert out["review"].verdict == "accept"
    assert out["needs_human"] is False
    assert out["stop_reason"] == "accepted"
    assert [h["iteration"] for h in out["history"]] == [0, 1]
    assert out["history"][1]["score"] > out["history"][0]["score"]
    # 6 вызовов: brief, plan, write, review, revise, review
    assert stats["usage"]["llm_calls"] == 6
    assert set(stats["timings"]) >= {"1_analyze", "2a_plan", "2b_tools", "3_write", "4_review", "4b_revise"}


def test_revision_limit_zero():
    stats: dict = {}
    out = build_chain(max_revisions=0, stats=stats).invoke({"request": REQUEST})["output"]
    assert out["revisions"] == 0
    assert out["needs_human"] is True
    assert out["stop_reason"] == "revision_limit"
    assert stats["usage"]["llm_calls"] == 4              # правки не было


def test_higher_limit_still_stops_on_accept():
    out = build_chain(max_revisions=5).invoke({"request": REQUEST})["output"]
    assert out["revisions"] == 1                         # принял на первой правке, лимит не выеден
    assert out["stop_reason"] == "accepted"


def test_contract_rejects_bad_payload():
    with pytest.raises(ValidationError):
        Review(structure=11, clarity=9, grounding=8, audience_fit=9, issues=[], verdict="accept")
    with pytest.raises(ValidationError):
        Review(structure=8, clarity=8, grounding=8, audience_fit=8, issues=[], verdict="maybe")


def test_tool_failure_does_not_break_chain():
    plan = ToolPlan(reasoning="проверка деградации",
                    calls=[ToolCall(tool="calculator", query="import os", reason="невалидное выражение")])
    obs = execute_plan(plan)
    assert len(obs) == 1 and obs[0].ok is False
    assert "инструмент не сработал" in obs[0].content