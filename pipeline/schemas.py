"""Типизированные контракты между звеньями цепочки.

Главная идея: шаги обмениваются не свободным текстом, а валидированными
структурами. Ошибка формата ловится Pydantic сразу, а не «размазывается» дальше.
"""
from typing import Literal
from pydantic import BaseModel, Field


class Brief(BaseModel):
    """Шаг 1: результат анализа задачи."""
    topic: str = Field(description="Уточнённая тема материала")
    audience: str = Field(description="Для кого пишем")
    goal: str = Field(description="Что читатель должен понять/сделать; сюда же явные допущения")
    tone: str = Field(description="Тон и стиль")
    target_words: int = Field(default=500, ge=150, le=3000)
    outline: list[str] = Field(description="3–6 пунктов плана")
    need_external_facts: bool = Field(description="Нужны ли внешние данные")
    search_queries: list[str] = Field(default_factory=list, description="0–3 запроса, если факты нужны")


class ToolCall(BaseModel):
    tool: Literal["knowledge_base", "web_search", "calculator"]
    query: str = Field(description="Ключевые слова / поисковый запрос / арифметическое выражение")
    reason: str = Field(description="Зачем нужен именно этот вызов")


class ToolPlan(BaseModel):
    """Шаг 2а: решение планировщика."""
    reasoning: str
    calls: list[ToolCall] = Field(default_factory=list)


class Observation(BaseModel):
    """Шаг 2б: результат исполнения инструмента."""
    tool: str
    query: str
    content: str
    ok: bool = True


class Review(BaseModel):
    """Шаг 4: рубрика ревью."""
    structure: int = Field(ge=1, le=10, description="Соответствие плану и логика")
    clarity: int = Field(ge=1, le=10, description="Ясность языка")
    grounding: int = Field(ge=1, le=10, description="Опора на данные инструментов, отсутствие выдумок")
    audience_fit: int = Field(ge=1, le=10, description="Попадание в аудиторию и тон")
    issues: list[str] = Field(default_factory=list, description="Конкретные правки, максимум 5")
    verdict: Literal["accept", "revise"]

    @property
    def score(self) -> float:
        return round((self.structure + self.clarity + self.grounding + self.audience_fit) / 4, 2)