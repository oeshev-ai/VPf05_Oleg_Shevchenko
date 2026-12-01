"""CLI: python main.py "задача" | --demo | -f FILE | --check-search"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-звенная LangChain-цепочка: статья + ревью")
    p.add_argument("request", nargs="?", help="текст задачи (или запрос для --check-search)")
    p.add_argument("-f", "--file", help="файл с текстом задачи")
    p.add_argument("--demo", action="store_true", help="офлайн-режим без API-ключа")
    p.add_argument("--out", help="папка для артефактов (по умолчанию runs/<timestamp>)")
    p.add_argument("--max-revisions", type=int, default=1, help="потолок итераций правки")
    p.add_argument("--fail-on-review", action="store_true",
                   help="exit code 2, если текст не принят ревьюером (для CI)")
    p.add_argument("--check-search", action="store_true",
                   help="диагностика доступности поисковых движков и выход")
    return p.parse_args()


def silence_noisy_loggers() -> None:
    """ddgs/primp болтают на каждый движок — глушим, ошибки мы ловим сами."""
    for noisy in ("ddgs", "primp", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)


def run_check_search(query: str) -> int:
    from pipeline.tools import check_search, recommended_backend

    print(f"Диагностика веб-поиска: «{query}» | timeout={os.getenv('SEARCH_TIMEOUT', '8')}s "
          f"| region={os.getenv('SEARCH_REGION', 'ru-ru')}\n")
    report = check_search(query)
    print(f"{'движок':<16}{'статус':<8}{'рез.':<6}{'сек':<8}ошибка")
    print("-" * 56)
    for row in report:
        print(f"{row['engine']:<16}{'OK' if row['ok'] else 'FAIL':<8}"
              f"{row['results']:<6}{row['seconds']:<8}{row['error']}")

    suggestion = recommended_backend(report)
    if suggestion:
        print(f"\nРабочие движки → добавь в .env:\nSEARCH_BACKEND={suggestion}")
        return 0
    print("\nНи один движок не доступен. Варианты: TAVILY_API_KEY (поисковый API), "
          "DDGS_PROXY (прокси), либо работай на knowledge_base / --demo.")
    return 1


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.demo:
        os.environ["DEMO"] = "1"

    if args.check_search:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        silence_noisy_loggers()
        return run_check_search(args.request or "вред курения для здоровья")

    # папку создаём ДО запуска — лог пишется в файл с первой строки
    out_dir = Path(args.out) if args.out else Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "run.log", encoding="utf-8")],
    )
    silence_noisy_loggers()

    if args.request:
        request = args.request
    elif args.file:
        request = Path(args.file).read_text(encoding="utf-8")
    else:
        request = Path("examples/request.txt").read_text(encoding="utf-8")

    from pipeline.chain import build_chain

    stats: dict = {}
    started = datetime.now()
    state = build_chain(max_revisions=args.max_revisions, stats=stats).invoke({"request": request})
    finished = datetime.now()
    output = state["output"]
    demo = os.getenv("DEMO") == "1"

    (out_dir / "article.md").write_text(output["article"], encoding="utf-8")
    trace = {
        "meta": {
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": finished.isoformat(timespec="seconds"),
            "duration_sec": round((finished - started).total_seconds(), 2),
            "model": "demo-stub" if demo else os.getenv("MODEL_NAME", "gpt-4o-mini"),
            "demo": demo,
            "max_revisions": args.max_revisions,
            "structured_mode": os.getenv("STRUCTURED_MODE", "native"),
            "search": {
                "provider": "tavily" if os.getenv("TAVILY_API_KEY") else "ddgs",
                "backend": os.getenv("SEARCH_BACKEND", "auto"),
                "timeout": int(os.getenv("SEARCH_TIMEOUT", "8")),
                "region": os.getenv("SEARCH_REGION", "ru-ru"),
            },
        },
        "request": state["request"],
        "step1_brief": state["brief"].model_dump(),
        "step2_plan": state["plan"].model_dump(),
        "step2_observations": [o.model_dump() for o in state["observations"]],
        "step3_draft": state["draft"],
        "step4_review_first": state["review"].model_dump(),
        "step4_review_final": {**output["review"].model_dump(), "score": output["review"].score},
        "revision_history": output["history"],
        "revisions": output["revisions"],
        "stop_reason": output["stop_reason"],
        "needs_human": output["needs_human"],
        "timings_sec": stats.get("timings", {}),
        "usage": stats.get("usage", {}),
        "tools": {"ok": stats.get("tools_ok", 0), "failed": stats.get("tools_failed", 0)},
        "final_article": output["article"],
    }
    (out_dir / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(output["article"])
    print("=" * 70)
    print(f"Ревью: {output['review'].verdict} | балл {output['review'].score}/10 | правок: {output['revisions']}")
    print(f"Стоп: {output['stop_reason']} | требует человека: {output['needs_human']}")
    print(f"Вызовов LLM: {stats.get('usage', {}).get('llm_calls', 0)} | "
          f"токены: {stats.get('usage', {}).get('total_tokens', 0)} | "
          f"время: {trace['meta']['duration_sec']}s")
    print("Тайминги звеньев:", stats.get("timings", {}))
    if trace["tools"]["failed"]:
        print(f"⚠ Инструментов недоступно: {trace['tools']['failed']} → python main.py --check-search")
    print(f"Артефакты: {out_dir/'article.md'} , {out_dir/'trace.json'} , {out_dir/'run.log'}")

    return 2 if args.fail_on_review and output["needs_human"] else 0


if __name__ == "__main__":
    sys.exit(main())