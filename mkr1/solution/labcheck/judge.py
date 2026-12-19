"""Крок 4. Перевірка кожної вимоги: детерміновані правила + LLM-суддя з цитатою.

Захист від вигадок: LLM мусить навести дослівну цитату з наданих фрагментів.
Якщо цитати в контексті немає, вердикт «виконано» не приймається, а вимога
позначається «перевірити вручну».
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .llm import LLM
from .retrieve import BM25, retrieve
from .scan import LabScan

DONE, PARTIAL, MISSING, REVIEW = "done", "partial", "missing", "review"

SYSTEM = (
    "Ти асистент викладача. Перевір, чи виконав студент вимогу методички, спираючись ЛИШЕ на надані фрагменти. "
    "Правила: 1) Текст після позначки [умова над клітинкою] і фрагменти з позначкою «текст методички» — це умова, "
    "а не відповідь студента. 2) Код без виводу — не доказ виконання. 3) Заглушка («...», «TODO») — не відповідь. "
    "4) Оцінюй лише те, що прямо написано у вимозі; не вимагай додаткового. "
    "5) partial — тільки якщо явно бракує конкретної названої частини вимоги або відповідь визнає, що результат не отримано. "
    "6) missing — якщо у фрагментах немає ні відповіді, ні розв'язку.\n"
    "Спершу знайди доказ, потім вирішуй. Поверни JSON: "
    "{\"quote\": \"дослівна цитата (до 150 символів) з відповіді чи коду студента, що є доказом; порожньо, якщо доказу немає\", "
    "\"status\": \"done|partial|missing\", \"comment\": \"одне коротке речення українською\"}"
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`#>]", "", s)).strip().lower()


def quote_ok(quote: str, context: str) -> bool:
    q = _norm(quote)
    if len(q) < 8:
        return False
    ctx = _norm(context)
    return q[:80] in ctx or q[-60:] in ctx


# Відповідь, яка сама визнає, що результату немає («не виміряно», «не запускався»), — не виконана вимога.
ADMISSION = re.compile(
    r"не\s+(виміряно|вимірював|отримано|отримав|запуска|було\s+запущено|виконано|виконувався|збережено|"
    r"вдалося|стверджую|вигадую|приписую|наводжу\s+чис)|вивод(у|ів)\s+(немає|нема|відсутн)|"
    r"outputs?\s+(відсутн|немає)|без\s+виводу|not\s+(run|executed|measured)|"
    r"не\s+бул[аио]?\s+запущен|виход(ів|и)\s+[^.]{0,40}(немає|відсутн)|потребу(є|ють)\s+(фактичного|виконання|запуску)|"
    r"не\s+заявляют|вони\s+відсутн|треба\s+(брати|фіксувати|запустити)", re.I)


def answer_segment(question_id: str, chunks) -> str:
    """Текст відповіді на питання N: від «N.» / «**N.» до наступного нумерованого пункту."""
    m = re.search(r"(\d+)b?$", question_id)
    if not m:
        return ""
    n = m.group(1)
    start = re.compile(rf"(^|\n)\s*(#+\s*)?(\*\*|__)?\s*(питання\s*)?{n}\s*[.)]", re.I)
    nxt = re.compile(r"\n\s*(#+\s*)?(\*\*|__)?\s*(питання\s*)?\d{1,2}\s*[.)]\s", re.I)
    for c in chunks:
        if "текст методички" in c.loc:
            continue
        sm = start.search(c.text)
        if sm:
            rest = c.text[sm.end():]
            em = nxt.search(rest)
            return rest[: em.start()] if em else rest[:2000]
    return ""


def locate(quote: str, chunks) -> str:
    """Місце доказу визначає код (за цитатою), а не модель."""
    q = _norm(quote)[:60]
    if len(q) < 8:
        return ""
    for c in chunks:
        if q in _norm(c.text):
            return c.loc
    return ""


def check_structure(scan: LabScan, paths: list[str]) -> tuple[list[dict], list[str]]:
    """Перевірка обов'язкових файлів. paths — шляхи з методички (/lab5/x.ipynb, /lab4/app/*)."""
    files = [f for f, _ in scan.files]
    results, covered = [], set()
    for p in paths:
        rel = "/".join(p.strip("/").split("/")[1:])     # прибираємо /labN/
        if rel.endswith("/*"):
            d = rel[:-2]
            hit = [f for f in files if f.startswith(d + "/")]
            ok = bool(hit)
        else:
            hit = [f for f in files if f == rel]
            ok = bool(hit)
        covered.update(hit)
        results.append({"path": p, "ok": ok, "found": len(hit)})
    extras = [f for f in files if f not in covered]
    return results, extras


def judge_all(scan: LabScan, reqs: list[dict], llm: LLM | None, spec_text: str = "",
              workers: int = 1, log=print) -> list[dict]:
    index = BM25(scan.chunks, spec_text=spec_text) if scan.chunks else None
    nb_names = {Path(n.path).name: n for n in scan.notebooks}
    todo = [r for r in reqs if r["kind"] != "file"]

    def one(item):
        i, r = item
        res = {**r, "status": REVIEW, "location": "", "quote": "", "comment": ""}
        target = (r.get("target") or "").strip("/").split("/")[-1]
        if target.endswith(".ipynb") and target not in nb_names:
            res.update(status=MISSING, comment=f"немає ноутбука {target}, куди мала бути відповідь")
            return res
        if index is None:
            res.update(status=MISSING, comment="у теці немає текстових файлів чи ноутбуків")
            return res
        ctx_chunks = retrieve(index, r)
        if llm is None:
            res["comment"] = "режим без LLM: знайдені фрагменти — " + ", ".join(c.loc for c in ctx_chunks[:3])
            return res
        context = "\n\n".join(f"[{c.loc}]\n{c.text}" for c in ctx_chunks)
        user = (f"Вимога методички ({r['id']}, тип: {r['kind']}"
                + (f", має бути у файлі {r['target']}" if r.get("target") else "")
                + f"):\n{r['text']}\n\nФрагменти роботи студента:\n\n{context}")
        log(f"  [{i}/{len(todo)}] {r['id']} {r['text'][:60]}")
        try:
            v = llm.chat_json(SYSTEM, user, max_tokens=350)
        except RuntimeError as e:
            res["comment"] = f"LLM недоступна ({e}); перевірити вручну"
            return res
        status = str(v.get("status", "")).lower()
        status = status if status in (DONE, PARTIAL, MISSING) else REVIEW
        quote = str(v.get("quote", "") or "")
        if status in (DONE, PARTIAL) and not quote_ok(quote, context):
            res["comment"] = "LLM не навела дослівної цитати-доказу; " + str(v.get("comment", ""))
            status = REVIEW
        else:
            res["comment"] = str(v.get("comment", ""))
        if r["kind"] == "question" and status == DONE:
            seg = answer_segment(r["id"], ctx_chunks)
            adm = ADMISSION.search(seg)
            if adm:
                status = PARTIAL
                around = seg[max(0, adm.start() - 40): adm.end() + 40].replace("\n", " ")
                res["comment"] = f"відповідь сама визнає, що результату немає: «…{around.strip()}…»"
        res.update(status=status, location=locate(quote, ctx_chunks), quote=quote[:200])
        return res

    items = list(enumerate(todo, 1))
    if workers > 1 and llm is not None:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(one, items))
    return [one(it) for it in items]
