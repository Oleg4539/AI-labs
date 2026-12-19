"""Крок 1. Методичка -> структурований список вимог (JSON).

* Обов'язкова структура файлів і розподіл питань по ноутбуках витягуються
  детерміновано (регулярні вирази) — тут помилятися не можна.
* Усе інше (питання, завдання, пункти звіту) виділяє LLM по фрагментах
  методички. Результат кешується у specs/<назва>.req.json: людина може
  один раз переглянути й поправити список, далі він перевикористовується.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .llm import LLM

KINDS = {"question", "task", "report", "file"}

SYSTEM = (
    "Ти асистент викладача. Тобі дають фрагмент методички до лабораторної роботи. "
    "Виділи з нього ВСІ вимоги, виконання яких можна перевірити у файлах студента: "
    "теоретичні питання, практичні завдання, пункти звіту, обов'язкові файли. "
    "Не вигадуй вимог, яких немає у фрагменті. Пропускай: нумеровані теоретичні питання (їх обробляють окремо), "
    "списки матеріалів і посилань, дедлайни, загальні описи, інструкції як здавати роботу (форма, посилання, структура файлів).\n"
    "Поверни JSON: {\"requirements\": [{\"id\": \"номер пункту з методички, напр. 0.1.5 або 1.3\", "
    "\"kind\": \"task|report\", \"text\": \"суть вимоги, до 200 символів\", "
    "\"target\": \"один із файлів зі списку, де це має бути зроблено, або порожньо\"}]}"
)


def split_sections(text: str, max_chars: int = 3500) -> list[str]:
    """Ріже методичку на фрагменти по межах абзаців, не довші за max_chars."""
    paras = re.split(r"\n\s*\n", text)
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > max_chars and cur:
            chunks.append(cur)
            cur = ""
        cur += p + "\n\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def structure_paths(text: str) -> list[str]:
    """Шляхи з блоку «Структура файлів на репозиторії» (рядки на кшталт /lab5/x.ipynb)."""
    paths = []
    for block in re.findall(r"```(.*?)```", text, flags=re.S):
        for line in block.splitlines():
            line = line.strip().split("(")[0].strip()
            if re.match(r"^/[\w\-./*]+$", line) and "..." not in line:
                paths.append(line)
    return list(dict.fromkeys(paths))


def question_routing(text: str) -> list[tuple[int, int, str]]:
    """«питання 1–10 — до `01_bert_head.ipynb`» -> [(1, 10, '01_bert_head.ipynb'), ...]."""
    rules = []
    for a, b, f in re.findall(r"(\d+)\s*[–\-]\s*(\d+)\s*[—\-–]+\s*до\s*`([^`]+)`", text):
        rules.append((int(a), int(b), f))
    return rules


NUM_LINE = re.compile(r"^\s*(\d{1,2})\.\s+(\S.*)$")


def numbered_questions(text: str) -> list[tuple[str, str]]:
    """Нумеровані теоретичні питання: список «1. ... 2. ...» одразу після слів «питання»/«запитання».

    Терпимо до неакуратної нумерації в методичках (два пункти «2.», пропущений «9.»):
    список триває, поки номер не зменшиться або не почнеться заголовок.
    """
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        m = NUM_LINE.match(lines[i])
        ctx = "\n".join(lines[max(0, i - 8):i]).lower()
        if m and m.group(1) == "1" and re.search(r"питан|запитан", ctx):
            run, prev, j = [], 0, i
            while j < len(lines):
                if lines[j].lstrip().startswith("#"):
                    break
                m2 = NUM_LINE.match(lines[j])
                if m2:
                    n = int(m2.group(1))
                    if n < prev or n > prev + 2:
                        break
                    qid = str(n) if n != prev else f"{n}b"
                    run.append((qid, m2.group(2).strip()))
                    prev = n
                j += 1
            if len(run) >= 3 and sum("?" in q for _, q in run) * 2 >= len(run):
                out += run
            i = j
            continue
        i += 1
    return out


def _norm_kind(k: str) -> str:
    k = (k or "").strip().lower()
    return k if k in KINDS else "task"


def extract(spec_path: Path, llm: LLM | None, cache: bool = True, log=print) -> dict:
    text = spec_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    cache_path = spec_path.with_suffix(".req.json")
    if cache and cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("spec_sha") == digest and (data.get("llm") or llm is None):
            log(f"  вимоги з кешу: {cache_path.name} ({len(data['requirements'])} шт.)")
            return data

    reqs: list[dict] = []
    # 1) детерміновано: структура файлів
    for p in structure_paths(text):
        reqs.append({"id": "struct", "kind": "file", "text": f"Файл/тека за структурою: {p}",
                     "target": p, "source": "regex"})
    files = [Path(p).name for p in structure_paths(text) if not p.endswith("*")]
    routing_note = "".join(line + "\n" for line in text.splitlines()
                           if re.search(r"\.ipynb`?.*(звіт|відповід)|(звіт|відповід).*\.ipynb", line))[:1500]
    # 2) LLM: завдання й пункти звіту по фрагментах
    if llm is not None:
        chunks = split_sections(text)
        for i, ch in enumerate(chunks, 1):
            log(f"  LLM: фрагмент методички {i}/{len(chunks)}")
            obj = llm.chat_json(SYSTEM, f"Файли роботи за методичкою: {', '.join(files) or 'не вказано'}\n"
                                        f"{routing_note}\nФрагмент методички:\n\n" + ch)
            for r in obj.get("requirements", []) if isinstance(obj, dict) else []:
                if not isinstance(r, dict) or not str(r.get("text", "")).strip():
                    continue
                kind = _norm_kind(r.get("kind"))
                if kind in ("file", "question"):   # файли й питання беремо детерміновано
                    continue
                target = Path(str(r.get("target", "") or "").strip().strip("/")).name
                reqs.append({"id": "з." + str(r.get("id", "")).strip(), "kind": kind,
                             "text": str(r["text"]).strip()[:300],
                             "target": target if target in files else "", "source": "llm"})
    # 3) детерміновано: нумеровані теоретичні питання
    for qid, q in numbered_questions(text):
        reqs.append({"id": f"п.{qid}", "kind": "question", "text": q[:300], "target": "", "source": "regex"})
    # 4) розподіл питань по ноутбуках
    routing = question_routing(text)
    for r in reqs:
        if r["kind"] != "question":
            continue
        m = re.search(r"(\d+)b?$", r["id"])
        if m and routing:
            n = int(m.group(1))
            for a, b, f in routing:
                if a <= n <= b:
                    r["target"] = f
    reqs = _dedupe(reqs)
    for i, r in enumerate(reqs, 1):
        r["n"] = i
    data = {"spec": spec_path.name, "spec_sha": digest, "llm": llm is not None, "requirements": reqs}
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  вимог виділено: {len(reqs)} -> {cache_path.name}")
    return data


def _dedupe(reqs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in reqs:
        key = (r["kind"], re.sub(r"\W+", "", r["text"].lower())[:60])
        qkey = (r["kind"], r["id"]) if r["kind"] == "question" and r["id"] else None
        if key in seen or (qkey and qkey in seen):
            continue
        seen.add(key)
        if qkey:
            seen.add(qkey)
        out.append(r)
    return out
