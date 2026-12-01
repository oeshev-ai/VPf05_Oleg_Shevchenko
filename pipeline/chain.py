"""Сборка цепочки: 4 звена + управляемая петля правки, тайминги и трассировка."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnablePassthrough

from .llm import get_llm, structured
from .observability import UsageTracker, timed
from .prompts import BRIEF, PLAN, REVIEW, REVISE, WRITE
from .schemas import Brief, Observation, Review, ToolPlan
from .tools import execute_plan, format_observations, tools_catalog

log = logging.getLogger("chain")


def build_chain(llm=None, max_revisions: int = 1, stats: dict[str, Any] | None = None):
    """Собирает LCEL-граф.

    stats — необязательный словарь-приёмник: сюда пишутся timings, usage,
    stop_reason и статистика инструментов, чтобы main.py положил их в trace.json.
    """
    llm = llm or get_llm()
    stats = stats if stats is not None else {}
    timings: dict[str, float] = stats.setdefault("timings", {})
    tracker = UsageTracker()

    # ── ЗВЕНО 1: анализ задачи → Brief ────────────────────────────────────────
    analyze = timed(
        "1_analyze",
        RunnableLambda(lambda s: {"request": s["request"]}) | structured(llm, BRIEF, Brief),
        timings,
    )

    # ── ЗВЕНО 2а: подбор инструментов → ToolPlan ──────────────────────────────
    def plan_input(s: dict) -> dict:
        brief: Brief = s["brief"]
        log.info("Шаг 1 ✔ brief: «%s» | %s слов | аудитория: %s",
                 brief.topic, brief.target_words, brief.audience)
        return {"brief": brief.model_dump_json(indent=2), "catalog": tools_catalog()}

    select_tools = timed(
        "2a_plan",
        RunnableLambda(plan_input) | structured(llm, PLAN, ToolPlan),
        timings,
    )

    # ── ЗВЕНО 2б: исполнение инструментов (детерминированный код) ─────────────
    def run_tools(s: dict) -> list[Observation]:
        plan: ToolPlan = s["plan"]
        log.info("Шаг 2 ✔ план: %s | %s",
                 [c.tool for c in plan.calls] or "инструменты не нужны", plan.reasoning)
        observations = execute_plan(plan)
        for obs in observations:
            log.info("        %s(%s) → %s", obs.tool, obs.query, "ok" if obs.ok else "недоступен")
        stats["tools_ok"] = sum(1 for o in observations if o.ok)
        stats["tools_failed"] = sum(1 for o in observations if not o.ok)
        return observations

    tools_step = timed("2b_tools", RunnableLambda(run_tools), timings)

    # ── ЗВЕНО 3: генерация черновика ──────────────────────────────────────────
    def write_input(s: dict) -> dict:
        log.info("Шаг 3 · пишу черновик (%s пунктов плана)", len(s["brief"].outline))
        return {
            "request": s["request"],
            "brief": s["brief"].model_dump_json(indent=2),
            "facts": format_observations(s["observations"]),
        }

    write = timed("3_write", RunnableLambda(write_input) | WRITE | llm | StrOutputParser(), timings)

    # ── ЗВЕНО 4: ревью → Review ───────────────────────────────────────────────
    def review_input(s: dict) -> dict:
        return {
            "brief": s["brief"].model_dump_json(indent=2),
            "facts": format_observations(s["observations"]),
            "draft": s["draft"],
        }

    review = timed("4_review", RunnableLambda(review_input) | structured(llm, REVIEW, Review), timings)

    revise = timed(
        "4b_revise",
        RunnableLambda(lambda s: {
            "brief": s["brief"].model_dump_json(indent=2),
            "facts": format_observations(s["observations"]),
            "draft": s["draft"],
            "issues": s["issues"],
        }) | REVISE | llm | StrOutputParser(),
        timings,
    )

    # ── ЗВЕНО 4б: управляемая петля правки ────────────────────────────────────
    def finalize(s: dict, config: RunnableConfig) -> dict:
        draft, verdict = s["draft"], s["review"]
        best_draft, best_review = draft, verdict           # храним лучшую версию, а не последнюю
        history = [{"iteration": 0, "score": verdict.score,
                    "verdict": verdict.verdict, "issues": verdict.issues}]
        log.info("Шаг 4 ✔ ревью: %s (балл %.2f)", verdict.verdict, verdict.score)

        revisions, stop_reason = 0, "accepted"
        while verdict.verdict == "revise" and revisions < max_revisions:
            revisions += 1
            log.info("        правка #%s: %s", revisions, verdict.issues)
            draft = revise.invoke(
                {**s, "draft": draft, "issues": "\n".join(f"- {i}" for i in verdict.issues)},
                config,
            )
            verdict = review.invoke({**s, "draft": draft}, config)
            history.append({"iteration": revisions, "score": verdict.score,
                            "verdict": verdict.verdict, "issues": verdict.issues})
            log.info("        ревью после правки: %s (балл %.2f)", verdict.verdict, verdict.score)

            if verdict.score > best_review.score:
                best_draft, best_review = draft, verdict
            if verdict.score <= history[-2]["score"]:      # прогресса нет — дальше жечь токены бессмысленно
                stop_reason = "no_progress"
                log.info("        прогресса нет — останавливаю правки")
                break

        if best_review.verdict != "accept" and stop_reason != "no_progress":
            stop_reason = "revision_limit"

        needs_human = best_review.verdict != "accept"
        stats["usage"] = tracker.as_dict()                 # снимаем счётчики в конце прогона
        stats["stop_reason"] = stop_reason
        log.info("Итог: %s | балл %.2f | правок %s | стоп: %s | человек нужен: %s",
                 best_review.verdict, best_review.score, revisions, stop_reason, needs_human)

        return {
            "article": best_draft,
            "review": best_review,
            "revisions": revisions,
            "history": history,
            "needs_human": needs_human,
            "stop_reason": stop_reason,
        }

    # ── Граф: состояние течёт слева направо, каждый шаг добавляет свой ключ ───
    return (
        RunnablePassthrough.assign(brief=analyze)          # 1
        .assign(plan=select_tools)                         # 2а
        .assign(observations=tools_step)                   # 2б
        .assign(draft=write)                               # 3
        .assign(review=review)                             # 4
        .assign(output=RunnableLambda(finalize))           # 4б
    ).with_config(run_name="article_chain", callbacks=[tracker])