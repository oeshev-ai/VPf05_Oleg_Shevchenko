"""Инструменты цепочки. LLM их только выбирает — исполняет детерминированный Python.

Поиск: Tavily API (если есть ключ) → метаскрейпер ddgs → мягкий отказ Observation(ok=False).
Любой сбой изолируется в execute_plan, цепочка продолжает работу.
"""
from __future__ import annotations

import ast
import logging
import operator
import os
import re
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

from .schemas import Observation, ToolPlan

log = logging.getLogger("chain")

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.md"
MAX_CALLS = 4                      # потолок вызовов инструментов на прогон
MAX_OBSERVATION_CHARS = 1500       # чтобы не раздувать промпт автора
SEARCH_CACHE_TTL = 30 * 60         # секунды
_SEARCH_CACHE: dict[str, tuple[float, str]] = {}
_TAVILY_BLOCKED = False            # предохранитель: 403/401 → не долбим API до конца прогона

PROBE_BACKENDS = ("mojeek", "wikipedia", "bing", "duckduckgo", "brave", "yahoo", "startpage", "google")


# ══════════════════════════ 1. База знаний ══════════════════════════
def knowledge_base(query: str) -> str:
    """Наивный лексический retrieval по локальным проверенным заметкам. Без сети."""
    if not KB_PATH.exists():
        raise RuntimeError("база знаний не найдена")
    sections = [s.strip() for s in re.split(r"^## ", KB_PATH.read_text(encoding="utf-8"), flags=re.M) if s.strip()]
    terms = re.findall(r"[а-яa-z0-9]{4,}", query.lower())
    scored = sorted(
        ((sum(sec.lower().count(t[:6]) for t in terms), sec) for sec in sections),
        key=lambda pair: -pair[0],
    )
    top = [sec for score, sec in scored[:2] if score > 0]
    if not top:
        raise RuntimeError(f"по запросу «{query}» ничего не найдено")
    return "\n\n".join("## " + s[:800] for s in top)


# ══════════════════════════ 2. Настройки поиска ══════════════════════════
def _verify_setting():
    """SEARCH_VERIFY: 1/0 или путь к CA-сертификату (для корпоративного MITM)."""
    raw = os.getenv("SEARCH_VERIFY", "1")
    if raw.lower() in ("0", "false", "no"):
        return False
    if raw.lower() in ("1", "true", "yes"):
        return True
    return raw


def _search_settings() -> dict:
    return {
        "timeout": int(os.getenv("SEARCH_TIMEOUT", "8")),
        "backend": os.getenv("SEARCH_BACKEND", "auto"),
        "region": os.getenv("SEARCH_REGION", "ru-ru"),
        "max_results": int(os.getenv("SEARCH_MAX_RESULTS", "3")),
        "proxy": os.getenv("DDGS_PROXY") or None,
        "verify": _verify_setting(),
    }


def _normalize_query(query: str) -> str:
    """Brief иногда отдаёт запрос с точкой на конце — чистим."""
    return re.sub(r"\s+", " ", query.strip().rstrip(".,;:!?")).strip()


def _format_rows(rows: list[dict], body_key: str, url_key: str) -> str:
    return "\n".join(
        f"- {r.get('title', 'без заголовка')}: {(r.get(body_key) or '')[:400]} ({r.get(url_key, '')})"
        for r in rows
    )


def _proxy_alive(proxy: str, timeout: float = 1.5) -> bool:
    """Pre-flight: слушает ли кто-то на host:port из DDGS_PROXY."""
    parsed = urlparse(proxy)
    if not parsed.hostname or not parsed.port:
        return False
    try:
        with socket.create_connection((parsed.hostname, parsed.port), timeout=timeout):
            return True
    except OSError:
        return False


# ══════════════════════════ 3. Провайдеры поиска ══════════════════════════
def _tavily(query: str, settings: dict) -> str:
    """Поисковый API: стабильно, быстро, отдаёт текст страниц. Нужен TAVILY_API_KEY."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("TAVILY_API_KEY не задан")
    try:
        import httpx  # транзитная зависимость openai-SDK
    except ImportError as exc:
        raise RuntimeError("нужен httpx: pip install httpx") from exc

    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": settings["max_results"], "search_depth": "basic"},
        timeout=settings["timeout"],
        proxy=os.getenv("TAVILY_PROXY") or None,   # httpx>=0.26; для socks5: pip install "httpx[socks]"
    )

    ctype = response.headers.get("content-type", "")
    if response.status_code >= 400:
        if "text/html" in ctype:
            raise RuntimeError(
                f"Tavily вернул HTML {response.status_code} вместо JSON — "
                "домен блокируется сетью/фильтром, ключ ни при чём"
            )
        raise RuntimeError(f"Tavily HTTP {response.status_code}: {response.text[:200]}")

    items = response.json().get("results", [])[: settings["max_results"]]
    rows = [i for i in items if (i.get("content") or "").strip()]
    if not rows:
        raise RuntimeError("Tavily не вернул содержательных результатов")
    return _format_rows(rows, "content", "url")


def _ddgs(query: str, settings: dict) -> str:
    """Фолбэк-скрейпер. Может таймаутить/рейт-лимититься — это ожидаемо."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError("пакет ddgs не установлен: pip install ddgs") from exc

    proxy = settings["proxy"]
    if proxy and not _proxy_alive(proxy):
        raise RuntimeError(
            f"DDGS_PROXY={proxy} задан, но адрес не принимает соединения. "
            "Закомментируй DDGS_PROXY в .env или запусти прокси/Tor Browser"
        )

    with DDGS(timeout=settings["timeout"], proxy=proxy, verify=settings["verify"]) as ddgs:
        rows = list(ddgs.text(
            query,
            region=settings["region"],
            safesearch="moderate",
            max_results=settings["max_results"],
            backend=settings["backend"],
        ))
    rows = [r for r in rows if (r.get("body") or "").strip()]  # отсекаем typeahead-пустышки
    if not rows:
        raise RuntimeError("движки не вернули содержательных сниппетов")
    return _format_rows(rows, "body", "href")


def web_search(query: str) -> str:
    """Единая точка входа: API → скрейпер → понятный отказ. С меткой источника и кэшем."""
    global _TAVILY_BLOCKED
    query = _normalize_query(query)
    if not query:
        raise RuntimeError("пустой поисковый запрос")
    if os.getenv("DEMO") == "1":
        raise RuntimeError("демо-режим: веб-поиск отключён (офлайн-прогон)")

    provider = os.getenv("SEARCH_PROVIDER", "auto").lower()   # auto | tavily | ddgs | off
    if provider == "off":
        raise RuntimeError("веб-поиск отключён (SEARCH_PROVIDER=off)")

    cached = _SEARCH_CACHE.get(query)
    if cached and time.time() - cached[0] < SEARCH_CACHE_TTL:
        log.debug("        web_search: кэш по запросу «%s»", query)
        return cached[1] + "\n(результат из кэша)"

    settings = _search_settings()
    errors: list[str] = []

    # 1) поисковый API
    if provider in ("auto", "tavily") and os.getenv("TAVILY_API_KEY") and not _TAVILY_BLOCKED:
        try:
            result = _tavily(query, settings)
            result = "источник: Tavily API\n" + result
            _SEARCH_CACHE[query] = (time.time(), result)
            return result
        except Exception as exc:  # noqa: BLE001 — пробуем следующий провайдер
            message = str(exc)
            errors.append(f"tavily: {type(exc).__name__}")
            if "403" in message or "401" in message:
                _TAVILY_BLOCKED = True
                log.warning("        web_search: Tavily недоступен (403/401) — отключён до конца прогона")
            else:
                log.warning("        web_search: Tavily не сработал (%s), пробую ddgs", type(exc).__name__)
            if provider == "tavily":
                raise RuntimeError(f"поиск через Tavily не сработал: {message[:200]}") from exc

    # 2) фолбэк — метаскрейпер
    try:
        result = _ddgs(query, settings)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ddgs: {type(exc).__name__}")
        raise RuntimeError(
            "веб-поиск недоступен (" + "; ".join(errors) + "). "
            "Диагностика: python main.py --check-search"
        ) from exc

    result = f"источник: ddgs ({settings['backend']})\n" + result
    _SEARCH_CACHE[query] = (time.time(), result)
    return result


# ══════════════════════════ 4. Диагностика ══════════════════════════
def check_search(query: str = "вред курения для здоровья") -> list[dict]:
    """Какие провайдеры/движки реально доступны из этой сети (с текстом ошибки)."""
    settings = _search_settings()
    query = _normalize_query(query)
    report: list[dict] = []

    def probe(name: str, fn) -> None:
        started = time.perf_counter()
        try:
            text = fn()
            count = len([line for line in text.splitlines() if line.startswith("- ")])
            report.append({"engine": name, "ok": count > 0, "results": count,
                           "seconds": round(time.perf_counter() - started, 2),
                           "error": "" if count else "пустые сниппеты"})
        except Exception as exc:  # noqa: BLE001
            report.append({"engine": name, "ok": False, "results": 0,
                           "seconds": round(time.perf_counter() - started, 2),
                           "error": f"{type(exc).__name__}: {str(exc)[:120]}"})

    if os.getenv("TAVILY_API_KEY"):
        probe("tavily (API)", lambda: _tavily(query, settings))

    try:
        from ddgs import DDGS  # noqa: F401
    except ImportError:
        report.append({"engine": "ddgs", "ok": False, "results": 0, "seconds": 0.0,
                       "error": "пакет не установлен"})
        return report

    for backend in PROBE_BACKENDS:
        probe(backend, lambda b=backend: _ddgs(query, {**settings, "backend": b, "max_results": 2}))
    return report


def recommended_backend(report: list[dict], limit: int = 3) -> str:
    """Готовая строка для .env: самые быстрые из работающих движков."""
    working = [r for r in report if r["ok"] and r["engine"] not in ("tavily (API)", "ddgs")]
    working.sort(key=lambda r: r["seconds"])
    return ",".join(r["engine"] for r in working[:limit])


# ══════════════════════════ 5. Калькулятор (без eval) ══════════════════════════
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("слишком большая степень")
        return _BIN[type(node.op)](left, right)
    raise ValueError("разрешены только числа и арифметика")


def calculator(expression: str) -> str:
    expression = expression.strip()
    if len(expression) > 120:
        raise ValueError("слишком длинное выражение")
    return f"{expression} = {_eval(ast.parse(expression, mode='eval'))}"


# ══════════════════════════ 6. Реестр и исполнение ══════════════════════════
TOOLS = {
    "knowledge_base": {
        "fn": knowledge_base,
        "description": "Поиск по локальной базе проверенных заметок. Аргумент: ключевые слова. Работает всегда, без сети.",
    },
    "web_search": {
        "fn": web_search,
        "description": "Веб-поиск свежих фактов (API или метаскрейпер). Аргумент: поисковый запрос без знаков препинания в конце. Может быть недоступен.",
    },
    "calculator": {
        "fn": calculator,
        "description": "Точная арифметика. Аргумент: выражение, например '1200*4/1000'.",
    },
}


def tools_catalog() -> str:
    return "\n".join(f"- {name}: {meta['description']}" for name, meta in TOOLS.items())


def execute_plan(plan: ToolPlan) -> list[Observation]:
    """Исполнение плана: дедупликация, потолок вызовов, изоляция ошибок."""
    observations: list[Observation] = []
    seen: set[tuple[str, str]] = set()
    for call in plan.calls[:MAX_CALLS]:
        key = (call.tool, _normalize_query(call.query).lower())
        if key in seen:
            continue
        seen.add(key)
        meta = TOOLS.get(call.tool)
        if meta is None:
            observations.append(Observation(tool=call.tool, query=call.query,
                                            content="неизвестный инструмент", ok=False))
            continue
        started = time.perf_counter()
        try:
            content, ok = meta["fn"](call.query), True
        except Exception as exc:  # noqa: BLE001 — сбой инструмента не роняет цепочку
            content, ok = f"инструмент не сработал: {exc}", False
        log.debug("        %s отработал за %.2fs (%s)", call.tool, time.perf_counter() - started, ok)
        observations.append(Observation(tool=call.tool, query=call.query, content=content, ok=ok))
    return observations


def format_observations(observations: list[Observation]) -> str:
    if not observations:
        return "Внешние данные не потребовались."
    blocks = []
    for i, obs in enumerate(observations, 1):
        status = "" if obs.ok else " [НЕДОСТУПЕН]"
        body = obs.content[:MAX_OBSERVATION_CHARS]
        if len(obs.content) > MAX_OBSERVATION_CHARS:
            body += " …[обрезано]"
        blocks.append(f"[{i}] {obs.tool}({obs.query}){status}:\n{body}")
    return "\n\n".join(blocks)