"""Наблюдаемость цепочки: тайминги звеньев, счётчик вызовов LLM и токенов."""
from __future__ import annotations

import logging
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

log = logging.getLogger("chain")


class UsageTracker(BaseCallbackHandler):
    """Провайдер-агностичный счётчик: usage_metadata, фолбэк — llm_output.token_usage."""

    def __init__(self) -> None:
        self.llm_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.llm_errors = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.llm_calls += 1
        counted = False
        for generations in response.generations:
            for gen in generations:
                usage = getattr(getattr(gen, "message", None), "usage_metadata", None)
                if usage:
                    self.input_tokens += int(usage.get("input_tokens", 0) or 0)
                    self.output_tokens += int(usage.get("output_tokens", 0) or 0)
                    counted = True
        if not counted:
            usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
            self.input_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.output_tokens += int(usage.get("completion_tokens", 0) or 0)

    def on_llm_error(self, error, **kwargs) -> None:
        self.llm_errors += 1

    def as_dict(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "llm_errors": self.llm_errors,
        }


def timed(name: str, runnable: Runnable, timings: dict[str, float]) -> Runnable:
    """Обёртка звена: замеряет длительность, пишет в timings (уедет в trace.json).

    Длительность накапливается: ревью и правка могут вызываться несколько раз.
    config пробрасывается явно — иначе вложенный invoke потеряет callbacks.
    Размен: обёртка ломает стриминг/async, для батч-пайплайна это ок.
    """
    def _invoke(state, config: RunnableConfig):
        started = time.perf_counter()
        try:
            return runnable.invoke(state, config)
        finally:
            elapsed = time.perf_counter() - started
            timings[name] = round(timings.get(name, 0.0) + elapsed, 3)
            log.info("⏱ %-12s %.2fs", name, elapsed)

    return RunnableLambda(_invoke, name=name)