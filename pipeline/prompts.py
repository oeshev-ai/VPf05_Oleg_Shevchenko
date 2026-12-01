"""По одному промпту на роль. Маркер STAGE: нужен для офлайн-заглушки."""
from langchain_core.prompts import ChatPromptTemplate

BRIEF = ChatPromptTemplate.from_messages([
    ("system",
     "STAGE: BRIEF\n"
     "Ты — аналитик задачи. Преврати сырой запрос в машиночитаемое ТЗ.\n"
     "Правила: не выдумывай факты; при нехватке данных делай разумные допущения и фиксируй их в goal; "
     "search_queries заполняй только если действительно нужны внешние факты."),
    ("human", "Сырой запрос пользователя:\n{request}"),
])

PLAN = ChatPromptTemplate.from_messages([
    ("system",
     "STAGE: PLAN\n"
     "Ты — инженер по инструментам. Выбери МИНИМАЛЬНО необходимый набор вызовов.\n"
     "Доступные инструменты:\n{catalog}\n"
     "Правила: 0–3 вызова; не вызывай web_search, если need_external_facts=false; "
     "каждый вызов обоснуй в reason; для calculator передавай только арифметическое выражение; "
     "лучше меньше вызовов, но по делу."),
    ("human", "Brief:\n{brief}"),
])

WRITE = ChatPromptTemplate.from_messages([
    ("system",
     "STAGE: WRITE\n"
     "Ты — автор. Напиши статью в Markdown строго по brief.\n"
     "Правила: следуй outline; объём ±15% от target_words; опирайся ТОЛЬКО на блок «Данные инструментов»; "
     "не выдумывай цифры, ссылки и цитаты; если данных не хватает — пиши обобщённо и добавь раздел «Ограничения»."),
    ("human",
     "Запрос: {request}\n\nBrief:\n{brief}\n\nДанные инструментов:\n{facts}\n\nВерни только текст статьи."),
])

REVIEW = ChatPromptTemplate.from_messages([
    ("system",
     "STAGE: REVIEW\n"
     "Ты — строгий редактор-ревьюер, ты НЕ писал этот текст. Оцени черновик по 4 критериям (1–10).\n"
     "verdict='revise' только при критичных проблемах: средний балл < 7 или выдуманные факты. "
     "issues — конкретные правки (максимум 5), не переписывай статью сам."),
    ("human", "Brief:\n{brief}\n\nДанные инструментов:\n{facts}\n\nЧерновик:\n{draft}"),
])

REVISE = ChatPromptTemplate.from_messages([
    ("system",
     "STAGE: REVISE\n"
     "Ты — автор. Исправь черновик по замечаниям ревьюера, сохранив структуру и объём. "
     "Верни только полный исправленный текст статьи."),
    ("human", "Brief:\n{brief}\n\nДанные инструментов:\n{facts}\n\nЧерновик:\n{draft}\n\nЗамечания:\n{issues}"),
])