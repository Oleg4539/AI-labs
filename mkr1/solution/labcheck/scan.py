"""Крок 2 (інструменти). Сканування теки лабораторної без LLM.

Збирає дерево файлів, розбирає Jupyter-ноутбуки (клітинки, execution_count,
помилки, виводи) і текстові файли, ріже все на фрагменти для пошуку.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXT = {".md", ".txt", ".py", ".json", ".csv", ".yaml", ".yml", ".html", ".js", ".toml", ".cfg"}
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", "node_modules", ".venv", "venv"}
MAX_TEXT = 60_000          # скільки символів з одного текстового файлу індексуємо
MAX_OUT = 1_500            # скільки символів виводу клітинки беремо у фрагмент


@dataclass
class Chunk:
    loc: str               # «01_bert_head.ipynb#cell 42» або «README.md#1»
    text: str
    file: str


@dataclass
class NotebookInfo:
    path: str
    cells: int = 0
    code_cells: int = 0
    executed: int = 0
    with_output: int = 0
    errors: list = field(default_factory=list)       # [(cell_no, ename)]
    placeholders: list = field(default_factory=list)  # клітинки з «...» замість відповіді

    @property
    def unexecuted(self) -> int:
        return self.code_cells - self.executed


@dataclass
class LabScan:
    root: Path
    files: list = field(default_factory=list)         # [(relpath, size)]
    notebooks: list = field(default_factory=list)
    chunks: list = field(default_factory=list)


def _src(cell) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else str(s)


def _outputs_text(cell) -> tuple[str, list]:
    parts, errs = [], []
    for o in cell.get("outputs", []) or []:
        t = o.get("output_type")
        if t == "stream":
            parts.append("".join(o.get("text", "")))
        elif t in ("execute_result", "display_data"):
            d = o.get("data", {})
            if "text/plain" in d:
                parts.append("".join(d["text/plain"]))
            elif "image/png" in d:
                parts.append("[зображення]")
        elif t == "error":
            errs.append(o.get("ename", "Error"))
            parts.append(f"{o.get('ename')}: {o.get('evalue', '')}")
    return "\n".join(parts), errs


PLACEHOLDER = re.compile(r"^\s*(\d+\.|[-*]|відповідь:?)?\s*(\.\.\.|…|TODO)\s*$", re.I | re.M)


def scan_notebook(path: Path, rel: str) -> tuple[NotebookInfo, list]:
    info = NotebookInfo(path=rel)
    chunks = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # пошкоджений ноутбук — теж знахідка
        info.errors.append((0, f"не читається: {e}"))
        return info, chunks
    cells = nb.get("cells", [])
    info.cells = len(cells)
    last_md = ""
    for i, c in enumerate(cells, 1):
        src = _src(c)
        if c.get("cell_type") == "code":
            info.code_cells += 1
            if c.get("execution_count") is not None:
                info.executed += 1
            out, errs = _outputs_text(c)
            if out.strip():
                info.with_output += 1
            for e in errs:
                info.errors.append((i, e))
            body = f"[код]\n{src}\n[вивід]\n{out[:MAX_OUT]}" if out.strip() else f"[код]\n{src}\n[вивід відсутній]"
            # умова з markdown-клітинки над кодом: так пошук знаходить розв'язок «Вправи 3» за її текстом
            text = (f"[умова над клітинкою]\n{last_md}\n" if last_md else "") + body
        else:
            text = src
            if src.strip():
                last_md = src.strip()[:400]
            if PLACEHOLDER.search(src) and len(src) < 4000:
                info.placeholders.append(i)
        if not src.strip():
            continue
        pieces = split_answers(text) if c.get("cell_type") != "code" and len(text) > 2500 else [text]
        for piece in pieces:
            chunks.append(Chunk(loc=f"{rel}#cell {i}", text=piece, file=rel))
    return info, chunks


ANSWER_START = re.compile(r"^\s*(#{2,4}\s|(\*\*|__)?\s*(питання\s*)?\d{1,2}[.)]\s)", re.I)


def split_answers(text: str, size: int = 2000) -> list[str]:
    """Довгу markdown-клітинку з багатьма відповідями ріже по «**12.**», «### ...»."""
    blocks, cur = [], []
    for line in text.splitlines():
        if ANSWER_START.match(line) and cur:
            blocks.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    out, acc = [], ""
    for b in blocks:
        if acc and len(acc) + len(b) > size:
            out.append(acc)
            acc = ""
        acc += b + "\n"
    if acc.strip():
        out.append(acc)
    return out


def _split_text(text: str, size: int = 1800) -> list[str]:
    paras, out, cur = re.split(r"\n\s*\n", text), [], ""
    for p in paras:
        if len(cur) + len(p) > size and cur:
            out.append(cur)
            cur = ""
        cur += p + "\n\n"
    if cur.strip():
        out.append(cur)
    return out


def scan_lab(root: Path) -> LabScan:
    root = Path(root)
    scan = LabScan(root=root)
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts) or not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        scan.files.append((rel, p.stat().st_size))
        ext = p.suffix.lower()
        if ext == ".ipynb":
            info, ch = scan_notebook(p, rel)
            scan.notebooks.append(info)
            scan.chunks += ch
        elif ext in TEXT_EXT:
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[:MAX_TEXT]
            except Exception:
                continue
            if ext == ".csv":
                text = _csv_preview(text)
            for j, part in enumerate(_split_text(text), 1):
                scan.chunks.append(Chunk(loc=f"{rel}#{j}", text=part, file=rel))
    return scan


def _csv_preview(text: str, rows: int = 25) -> str:
    reader = csv.reader(io.StringIO(text))
    lines = []
    for i, row in enumerate(reader):
        if i >= rows:
            lines.append("...")
            break
        lines.append(" | ".join(row))
    return "\n".join(lines)
