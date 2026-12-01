"""Фабрика модели: реальный LLM или офлайн-заглушка (демо и тесты)."""
from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate

from .demo_data import DEMO_ANSWERS


class DemoChatModel(BaseChatModel):
    """Заготовленные ответы по маркеру STAGE. Ноль сети, ноль токенов, без состояния."""

    @property
    def _llm_type(self) -> str:
        return "demo-stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        if "STAGE: REVIEW" in prompt:
            # исправленный черновик узнаём по разделу «Ограничения» — тесты не зависят от порядка
            key = "REVIEW_2" if "## Ограничения" in prompt else "REVIEW_1"
        elif "STAGE: BRIEF" in prompt:
            key = "BRIEF"
        elif "STAGE: PLAN" in prompt:
            key = "PLAN"
        elif "STAGE: REVISE" in prompt:
            key = "REVISE"
        else:
            key = "WRITE"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=DEMO_ANSWERS[key]))])


def get_llm():
    if os.getenv("DEMO") == "1":
        print("· DEMO=1: офлайн-заглушка вместо LLM")
        return DemoChatModel()
    if not os.getenv("OPENAI_API_KEY"):
        print("· OPENAI_API_KEY не задан → включаю демо-режим")
        return DemoChatModel()
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        temperature=0.2,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )


def structured(llm, prompt, schema):
    """Типизированный выход звена.

    native (по умолчанию) — schema/tool-calling у провайдера;
    parser (STRUCTURED_MODE=parser) — инструкции в промпт + Pydantic-парсер,
    для локальных моделей без поддержки structured output.
    """
    parser = PydanticOutputParser(pydantic_object=schema)
    if isinstance(llm, DemoChatModel):
        return prompt | llm | parser
    if os.getenv("STRUCTURED_MODE", "native").lower() == "parser":
        instructed = ChatPromptTemplate.from_messages(
            list(prompt.messages) + [("system", "{format_instructions}")]
        ).partial(format_instructions=parser.get_format_instructions())
        return instructed | llm | parser
    return prompt | llm.with_structured_output(schema)