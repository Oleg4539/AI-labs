"""Крок 3. Пошук фрагментів роботи, релевантних вимозі (BM25 + правила).

BM25 обрано замість ембедингів свідомо: методичка й робота пишуться одними
й тими самими термінами (назви ноутбуків, функцій, параметрів), а BM25 не
потребує окремої моделі й працює миттєво на CPU.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .scan import Chunk

WORD = re.compile(r"[a-zA-Zа-яА-ЯіїєґІЇЄҐ0-9_']+")
STOP = set("""і й та а але або що це як для в у на з із до від по за не чи
the a an of to in is and or for with які який яка яке ви ваш ваша вашу""".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in WORD.findall(text.lower()):
        if w in STOP or len(w) < 2:
            continue
        out.append(w[:6] if len(w) > 6 and not w.isdigit() else w)  # грубий стемінг для української
    return out


def methodology_overlap(chunk_text: str, spec_tokens: set) -> float:
    t = set(tokens(chunk_text))
    return len(t & spec_tokens) / len(t) if t else 0.0


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75, spec_text: str = ""):
        self.chunks = chunks
        # фрагменти, що майже дослівно повторюють методичку (ноутбук-завдання), — не відповідь студента
        spec_tokens = set(tokens(spec_text))
        self.is_spec = [bool(spec_tokens) and len(c.text) > 150 and "[вивід" not in c.text
                        and methodology_overlap(c.text, spec_tokens) >= 0.9 for c in chunks]
        self.docs = [Counter(tokens(c.text + " " + c.loc)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        res = []
        for d, ln in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                if t in d:
                    f = d[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            res.append(s)
        return res


def question_number_hits(chunks: list[Chunk], n: int) -> list[int]:
    """Фрагменти, де явно стоїть номер питання: «**12.**», «Питання 12», «Q12», «### 12»."""
    pat = re.compile(rf"(^|\n)\s*(#+\s*)?(\*\*|__)?\s*(питання|відповідь|q|№)?\s*{n}\s*[.):]", re.I)
    return [i for i, c in enumerate(chunks) if pat.search(c.text)]


def retrieve(index: BM25, req: dict, k: int = 6, budget: int = 7000) -> list[Chunk]:
    if req["kind"] in ("task", "report"):   # складені завдання потребують більше контексту
        k, budget = 8, 9000
    chunks = index.chunks
    scores = index.scores(req["text"] + " " + req.get("target", ""))
    target = (req.get("target") or "").strip("/").split("/")[-1]
    scores = [s * 0.2 if spec else s for s, spec in zip(scores, index.is_spec)]
    if target:  # вимога прив'язана до файлу: фрагменти з цього файлу важливіші
        scores = [s * 1.6 if c.file.endswith(target) else s for s, c in zip(scores, chunks)]
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    picked: list[int] = []
    if req["kind"] == "question":
        m = re.search(r"(\d+)b?$", req.get("id", ""))
        if m:
            hits = [i for i in question_number_hits(chunks, int(m.group(1))) if not index.is_spec[i]]
            if target:
                hits = [i for i in hits if chunks[i].file.endswith(target)] or hits
            hits.sort(key=lambda i: -(scores[i] + (5 if re.search(r"відповід|answer", chunks[i].text[:400], re.I) else 0)))
            picked += hits[:2]
    for i in order:
        if len(picked) >= k:
            break
        if scores[i] > 0 and i not in picked:
            picked.append(i)
    out, used = [], 0
    for i in picked:
        c = chunks[i]
        if index.is_spec[i]:
            c = Chunk(loc=c.loc + " (текст методички, не відповідь студента)", text=c.text, file=c.file)
        if used + len(c.text) > budget:
            c = Chunk(loc=c.loc, text=c.text[: max(budget - used, 300)], file=c.file)
        out.append(c)
        used += len(c.text)
        if used >= budget:
            break
    return out
