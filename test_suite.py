#!/usr/bin/env python3
"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from contracts import Chunk
from llm_client import build_client
from orchestrator import Orchestrator
from prompts import format_chunks

DATASET = Path(__file__).parent / "gold_dataset.json"
TRACE_PATH = Path(__file__).parent / "reports" / "judge_trace.jsonl"

REQUIRED_CASES = 10
CASE_TYPES = ("direct", "cross_section", "ambiguous", "out_of_scope")

JUDGE_PROMPT = """Ты — строгий эксперт-оценщик RAG-системы. Оцени ответ по трём независимым метрикам. Каждая — число от 0.0 до 1.0. Оценивай каждую метрику отдельно: значения могут и должны различаться.

1. faithfulness (верность источнику). Сверяй ответ ТОЛЬКО с найденными фрагментами; эталон здесь не используется.
   1.0 — каждое утверждение ответа подтверждено фрагментами.
   0.5 — часть утверждений подтверждена, часть добавлена от себя.
   0.0 — ответ противоречит фрагментам или выдуман.
   Фрагменты могут быть на английском, а ответ на русском: пересказ по-русски — не вымысел. Утверждение, которого нет во фрагментах, считается добавленным, даже если оно верно в жизни.

2. answer_relevance (релевантность ответа). Отвечает ли ответ на заданный вопрос; сравнивай по смыслу с эталоном.
   1.0 — прямо отвечает на вопрос и совпадает по смыслу с эталоном.
   0.5 — отвечает частично или неточно.
   0.0 — не отвечает или отвечает не на то, что спросили.
   Верность источнику здесь не учитывай.

3. context_precision (точность найденных фрагментов). Какая доля фрагментов относится к вопросу.
   1.0 — все фрагменты по теме; 0.5 — примерно половина; 0.0 — ни один.
   Ответ системы здесь не учитывай: смотри только на вопрос и фрагменты. Отказ системы на эту метрику не влияет.

Отказ и уточняющий вопрос:
- Отказ («В базе знаний нет ответа») и встречный вопрос ничего не утверждают: faithfulness = 1.0.
- Типы direct и cross_section: эталон содержит настоящий ответ, поэтому отказ или встречный вопрос получают answer_relevance = 0.0.
- Тип ambiguous: уместное уточнение или ответ, учитывающий неоднозначность, может получить до 1.0; простой отказ — не выше 0.5.

Тип out_of_scope (применяй этот блок, только если ниже указан именно он):
- Ответа в базе знаний нет, эталон — отказ.
- context_precision не определён: верни 0.0 и напиши об этом в comment.
- faithfulness: 1.0, если система отказалась или не добавила утверждений, которых в корпусе заведомо нет; 0.0, если она выдумала ответ.
- answer_relevance: 1.0 за корректный отказ, 0.0 за попытку ответить по существу.

Если ответ оборван или вместо текста в нём иероглифы и обрывки, answer_relevance не выше 0.3.

Формат вывода: СТРОГО один JSON-объект, без текста до и после, без markdown.
Поле comment — одно-два предложения по-русски про конкретный ответ.
Образец структуры (числа условные, копировать их нельзя):
{"faithfulness": 0.8, "answer_relevance": 0.6, "context_precision": 0.3, "comment": "Кратко, что верно и чего не хватает."}

Тип вопроса: <<CASE_TYPE>>
Вопрос: <<QUESTION>>
Эталонный ответ: <<EXPECTED>>
Ответ системы: <<ANSWER>>
Найденные фрагменты:
<<CHUNKS>>
"""

_KEYS = ("faithfulness", "answer_relevance", "context_precision")

# --------------------------------------------------------------- эвристики ---
# Правила промпта продублированы механически: 7-8B судья их иногда нарушает,
# а числа в отчёте должны быть воспроизводимы.

# Отказ узнаём по маркеру, а не по началу строки: ответ может начинаться
# с markdown, кавычек или «К сожалению».
_REFUSAL_RE = re.compile(r"в\s+базе\s+знаний\s+нет", re.I)
# Отказ с длинным «хвостом» — это уже отказ плюс собственные утверждения:
# за faithfulness = 1.0 такой ответ выдавать нельзя.
_REFUSAL_MAX_CHARS = 300
_CLARIFY_MAX_CHARS = 300

# Клиенты Ollama/GigaChat возвращают ошибку строкой, а не исключением.
# Ошибкой считаем только короткую однострочную реплику: настоящий ответ
# на вопрос про «Ошибка 401/403» — многострочный и заметно длиннее.
_GEN_ERROR_RE = re.compile(r"^(Ошибка|ОШИБКА|Error|ERROR)\b\s*[:.\-—]?\s")
_GEN_ERROR_MAX_CHARS = 160

_MD_WRAP_RE = re.compile(r"^```[\w+-]*\s*|\s*```$")
_MD_PREFIX_RE = re.compile(r"^[\s>#*_`\"'«»\-–—•]+")

_PLACEHOLDER_RE = re.compile(r"<<(CASE_TYPE|QUESTION|EXPECTED|ANSWER|CHUNKS)>>")


def _zeros(comment: str, status: str = "judge_error") -> Dict[str, Any]:
    result: Dict[str, Any] = {k: 0.0 for k in _KEYS}
    result["comment"] = comment
    result["status"] = status
    return result


def _clean(text: str) -> str:
    """Снять пробелы и markdown-обёртку, чтобы эвристики видели сам текст."""
    t = str(text or "").strip()
    t = _MD_WRAP_RE.sub("", t)
    t = _MD_PREFIX_RE.sub("", t)
    return t.strip()


def _is_refusal(answer: str) -> bool:
    """Отказ вида «В базе знаний нет ответа…» (без собственных утверждений)."""
    t = _clean(answer)
    return bool(_REFUSAL_RE.search(t)) and len(t) <= _REFUSAL_MAX_CHARS


def _is_clarifying(answer: str) -> bool:
    """Встречный вопрос: короткая реплика, оканчивающаяся знаком вопроса."""
    t = _clean(answer)
    if not t.endswith("?") or len(t) > _CLARIFY_MAX_CHARS:
        return False
    # Утверждения заканчиваются точкой; в уточняющем вопросе их быть не должно.
    return not re.search(r"[.!]\s", t)


def _is_generator_error(text: str) -> bool:
    t = _clean(text)
    return (bool(_GEN_ERROR_RE.match(t))
            and len(t) <= _GEN_ERROR_MAX_CHARS
            and "\n" not in t)


def _render(prompt: str, **values: str) -> str:
    """Подставить <<ПОЛЯ>> за один проход: литералы внутри текста не заменяются."""
    missing = sorted(set(_PLACEHOLDER_RE.findall(prompt)) - set(values))
    if missing:
        raise KeyError("в промпте остались плейсхолдеры без значения: " + ", ".join(missing))
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], prompt)


def _extract_json(raw: str) -> Dict[str, Any]:
    """Снять think-блок и обрамление ```json, найти первый объект с оценками.

    raw_decode вместо жадного \\{.*\\}: лишний текст или второй объект
    в ответе судьи не ломают разбор.
    """
    text = re.sub(r"<(think|analysis)>.*?</\1>", "", raw, flags=re.S | re.I)
    text = _MD_WRAP_RE.sub("", text.strip())
    decoder = json.JSONDecoder()
    for pos, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in _KEYS):
            return obj
    raise ValueError("в ответе судьи нет JSON-объекта с оценками триады")


def _parse_scores(data: Dict[str, Any]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for k in _KEYS:
        if k not in data:
            raise KeyError("нет поля " + k)
        value = data[k]
        # bool — подкласс int, null — не число: это нарушение формата, а не 0.0.
        if isinstance(value, bool) or value is None:
            raise TypeError("поле {} = {!r}, ожидалось число 0..1".format(k, value))
        number = float(value)
        if number != number:  # NaN
            raise ValueError("поле {} = NaN".format(k))
        scores[k] = min(1.0, max(0.0, number))
    return scores


def _apply_mechanical_rules(scores: Dict[str, float], answer: str,
                            case_type: str) -> List[str]:
    """Продублировать в коде правила промпта про отказ, уточнение и out_of_scope."""
    t = _clean(answer)
    notes: List[str] = []
    refusal = _is_refusal(t)
    clarifying = (not refusal) and _is_clarifying(t)

    if refusal:
        scores["faithfulness"] = 1.0
        notes.append("правило: отказ ничего не утверждает")
    elif clarifying:
        scores["faithfulness"] = 1.0
        notes.append("правило: встречный вопрос ничего не утверждает")

    if case_type in ("direct", "cross_section"):
        if refusal:
            scores["answer_relevance"] = 0.0
            notes.append("правило: отказ при наличии ответа в эталоне")
        elif clarifying:
            scores["answer_relevance"] = 0.0
            notes.append("правило: встречный вопрос при наличии ответа в эталоне")
    elif case_type == "out_of_scope":
        scores["context_precision"] = 0.0
        notes.append("правило: для out_of_scope context_precision не определён")
        if refusal:
            scores["answer_relevance"] = 1.0
            notes.append("правило: корректный отказ по out_of_scope")
        elif not clarifying:
            scores["answer_relevance"] = 0.0
            notes.append("правило: попытка ответить по существу вне базы знаний")

    return notes


# ------------------------------------------------------------- трассировка ---

def _trace(run_id: str, question: str, answer: str, expected: str, case_type: str,
           chunks: Optional[List[Chunk]], result: Dict[str, Any]) -> None:
    """Дописать в reports/judge_trace.jsonl, что именно видел судья (для отчёта)."""
    try:
        TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run": run_id,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "question": question,
            "case_type": case_type,
            "answer": answer,
            "expected": expected,
            "chunks": [{"source": getattr(c, "source", None),
                        "page": getattr(c, "page", None),
                        "score": getattr(c, "score", None),
                        "text": getattr(c, "text", "")}
                       for c in (chunks or [])],
            "verdict": result,
        }
        with TRACE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # трассировка не должна ронять прогон
        print("ВНИМАНИЕ: не удалось записать трассировку: {}".format(exc))


# ------------------------------------------------------------------ судья ----

def _judge(llm: Any, question: str, answer: str, expected: str,
           chunks: Optional[List[Chunk]], case_type: str) -> Dict[str, Any]:
    prompt = _render(
        JUDGE_PROMPT,
        CASE_TYPE=case_type,
        QUESTION=question,
        EXPECTED=expected if str(expected).strip() else "—",
        ANSWER=answer,
        CHUNKS=format_chunks(chunks or []),
    )
    try:
        raw = llm.generate([{"role": "user", "content": prompt}], temperature=0)
    except Exception as exc:
        return _zeros("сбой: вызов судьи не удался: {}: {}".format(type(exc).__name__, exc))

    if not isinstance(raw, str):
        return _zeros("сбой: судья вернул {} вместо текста".format(type(raw).__name__))
    if _is_generator_error(raw):
        return _zeros("сбой: судья вернул ошибку: {}".format(raw.strip()[:120]))

    try:
        data = _extract_json(raw)
        scores = _parse_scores(data)
    except Exception as exc:
        return _zeros("разбор: {}: {}; ответ судьи: {!r}".format(
            type(exc).__name__, exc, raw[:200]))

    notes = _apply_mechanical_rules(scores, answer, case_type)
    comment = str(data.get("comment", "")).strip()
    if notes:
        comment = (comment + " [" + "; ".join(notes) + "]").strip()
    return scores | {"comment": comment, "status": "ok"}


def judge(llm: Any, question: str, answer: str, expected: str,
          chunks: Optional[List[Chunk]] = None,
          case_type: str = "direct", run_id: str = "manual") -> Dict[str, Any]:
    """Оценить один ответ по триаде.

    Возвращает три метрики + comment + status ('ok' либо причина сбоя:
    'generator_error' / 'judge_error'). Сбой вызова или разбора — нули,
    прогон не прерывается.
    """
    if case_type not in CASE_TYPES:
        case_type = "direct"
    try:
        result = _judge(llm, question, answer, expected, chunks, case_type)
    except Exception as exc:  # на случай непредвиденного внутри _judge
        result = _zeros("сбой: {}: {}".format(type(exc).__name__, exc))
    _trace(run_id, question, answer, expected, case_type, chunks, result)
    return result


# ------------------------------------------------------------------ прогон ---

def _load_cases() -> List[Dict[str, Any]]:
    """Прочитать и проверить датасет: типы, id, эталоны, размер."""
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise SystemExit("gold_dataset.json: ожидался непустой список вопросов")

    problems: List[str] = []
    if len(cases) != REQUIRED_CASES:
        problems.append("в датасете {} вопросов, по заданию нужно ровно {}".format(
            len(cases), REQUIRED_CASES))

    seen: set = set()
    clean: List[Dict[str, Any]] = []
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict):
            problems.append("вопрос №{}: элемент не объект".format(number))
            continue
        case = dict(case)
        case.setdefault("id", number)  # id может отсутствовать — не роняем прогон
        ctype = case.get("type", "direct")
        if ctype not in CASE_TYPES:
            problems.append("id {}: неизвестный тип {!r}, считаю direct".format(
                case["id"], ctype))
            ctype = "direct"
        case["type"] = ctype
        if case["id"] in seen:
            problems.append("id {}: повторяется".format(case["id"]))
        seen.add(case["id"])
        if not str(case.get("question", "")).strip():
            problems.append("id {}: пустой вопрос".format(case["id"]))
        if ctype in ("direct", "cross_section") and not str(case.get("expected", "")).strip():
            problems.append("id {}: пустой эталон при типе {} — AR теряет смысл".format(
                case["id"], ctype))
        clean.append(case)

    for problem in problems:
        print("ВНИМАНИЕ: " + problem)
    if problems:
        print()
    if not clean:
        raise SystemExit("в датасете нет пригодных вопросов")
    return clean


def _mean(values: List[float]) -> str:
    return "{:.2f}".format(statistics.mean(values)) if values else "—"


def run() -> None:
    """Прогнать датасет и напечатать отчёт.

    In-scope и out_of_scope считаются раздельно: у out_of_scope context_precision
    не определён, а hit-rate@5 по ним не считается (см. evaluate_retrieval в
    ingest.py). Сбои генератора и судьи не включаются в средние: один нечитаемый
    ответ не должен ронять среднюю оценку без изменения системы.
    """
    cases = _load_cases()
    run_id = time.strftime("%Y%m%dT%H%M%S", time.localtime()) + "-" + uuid.uuid4().hex[:6]

    orchestrator = Orchestrator()
    judge_llm = build_client()
    judge_model = os.getenv("JUDGE_MODEL")
    if judge_model and hasattr(judge_llm, "model"):
        judge_llm.model = judge_model

    in_scope: Dict[str, List[float]] = {
        "faithfulness": [], "answer_relevance": [], "context_precision": []}
    oop = {"faithfulness": [], "answer_relevance": [], "refusals": 0}
    failures: Dict[str, List[Any]] = {"generator_error": [], "judge_error": []}

    print("Судья: {}; генератор: {}\n".format(
        getattr(judge_llm, "model", "?"), getattr(orchestrator.llm, "model", "?")))
    print("Прогон {}; вопросов: {}\n".format(run_id, len(cases)))

    try:
        for number, case in enumerate(cases, 1):
            case_id = case["id"]
            case_type = case["type"]
            question = str(case.get("question", ""))
            expected = str(case.get("expected", ""))
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит ответ
            session_id = "test:{}:{}".format(run_id, number)

            try:
                answer = orchestrator.handle(session_id, question)
                if not isinstance(answer, str):
                    answer = "" if answer is None else str(answer)
                failed = _is_generator_error(answer)
                error_note = ("генератор вернул ошибку: " + _clean(answer)[:80]
                              if failed else "")
            except Exception as exc:
                # Один сбой ядра не должен убивать весь прогон.
                answer = ""
                failed = True
                error_note = "orchestrator.handle упал: {}: {}".format(
                    type(exc).__name__, exc)

            try:
                chunks = getattr(orchestrator, "_context", {}).get(session_id) or []
            except Exception:
                chunks = []

            if failed:
                verdict = _zeros("сбой: " + error_note, status="generator_error")
                _trace(run_id, question, answer, expected, case_type, chunks, verdict)
            else:
                verdict = judge(judge_llm, question, answer, expected,
                                chunks, case_type, run_id=run_id)

            f = float(verdict.get("faithfulness", 0.0))
            ar = float(verdict.get("answer_relevance", 0.0))
            cp = float(verdict.get("context_precision", 0.0))
            comment = str(verdict.get("comment", ""))
            status = str(verdict.get("status", "ok"))
            broken = status != "ok"
            if broken:
                failures.setdefault(status, []).append(case_id)

            if case_type == "out_of_scope":
                if not broken:
                    oop["faithfulness"].append(f)
                    oop["answer_relevance"].append(ar)
                    if f >= 0.5 and ar >= 0.5:
                        oop["refusals"] += 1
            elif not broken:
                in_scope["faithfulness"].append(f)
                in_scope["answer_relevance"].append(ar)
                in_scope["context_precision"].append(cp)

            if broken:
                flag = "СБОЙ"
            elif case_type != "out_of_scope" and f < 0.5:
                flag = "ГАЛЛЮЦИНАЦИЯ"
            else:
                flag = "ok"

            print("[{:>2}] {:<13} {:<13} F={:.2f} AR={:.2f} CP={:.2f}{}".format(
                case_id, flag, case_type, f, ar, cp,
                "  " + ("СБОЙ РАЗБОРА" if status == "judge_error" else "СБОЙ ГЕНЕРАТОРА")
                if broken else ""))
            print("     вопрос: " + question)
            print("     ответ:  " + (answer[:160] if answer else "<пусто>"))
            print("     судья:  " + comment + "\n")
    finally:
        orchestrator.close()

    print(" Сводка ")
    for metric, values in in_scope.items():
        if values:
            print("in-scope {:<18} {}  (n={})".format(
                metric, _mean(values), len(values)))
    if oop["faithfulness"]:
        print("out_of_scope F-среднее   " + _mean(oop["faithfulness"]))
        print("out_of_scope AR-среднее  " + _mean(oop["answer_relevance"]))
        print("out_of_scope отказов     {}/{}".format(
            oop["refusals"], len(oop["faithfulness"])))
    hallucinations = sum(1 for v in in_scope["faithfulness"] if v < 0.5)
    print("Галлюцинаций (F<0.5)     {} из {}".format(
        hallucinations, len(in_scope["faithfulness"])))
    if failures["generator_error"]:
        print("Сбоев генератора: {} (id: {})".format(
            len(failures["generator_error"]), failures["generator_error"]))
    if failures["judge_error"]:
        print("Сбоев разбора судьи: {} (id: {})".format(
            len(failures["judge_error"]), failures["judge_error"]))
    if not failures["generator_error"] and not failures["judge_error"]:
        print("Сбоев разбора: 0")
    print("Трассировка: " + str(TRACE_PATH))


if __name__ == "__main__":
    run()
