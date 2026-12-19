"""Статистика запусків і порівняння з ручною («еталонною») перевіркою.

    python -m labcheck stats ../evidence/runs            -> usage_log.csv + таблиця
    python -m labcheck eval  run.json truth.csv          -> precision/recall пошуку проблем
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

PROBLEM = {"partial", "missing"}


def stats(runs_dir: str) -> None:
    rows = []
    for f in sorted(glob.glob(str(Path(runs_dir) / "*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if "results" not in d:
            continue
        c = {k: sum(1 for r in d["results"] if r["status"] == k) for k in ("done", "partial", "missing", "review")}
        rows.append({
            "run": Path(f).stem, "spec": d["spec"], "model": d["model"], "seconds": round(d["seconds"]),
            "llm_calls": d["llm"]["calls"],
            "tokens": d["llm"].get("prompt_tokens", 0) + d["llm"].get("completion_tokens", 0),
            "requirements": len(d["results"]), **c,
            "missing_files": sum(1 for s in d["structure"] if not s["ok"]), "extra_files": len(d["extras"]),
            "nb_unexecuted": sum(n["code_cells"] - n["executed"] for n in d["notebooks"]),
        })
    if not rows:
        print("Запусків не знайдено")
        return
    out = Path(runs_dir).parent / "usage_log.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(rows[0]) + " |")
    print("|" + "---|" * len(rows[0]))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r.values()) + " |")
    print(f"\nЗапусків: {len(rows)}, сумарно {sum(r['seconds'] for r in rows) / 60:.1f} хв. Записано {out}")


def _run_name(path: str) -> str:
    stem = Path(path).stem                     # 20261218-163309_lab1_old
    return stem.split("_", 1)[1] if "_" in stem else stem


def evaluate(runs_dir: str, labels_csv: str) -> list[dict]:
    """Порівнює останній запуск кожної роботи з еталонними мітками.

    labels.csv: run,id,truth[,source] — truth ∈ done|partial|missing.
    «Проблема» = partial або missing. Інструмент «підняв прапорець», якщо поставив
    partial, missing або review (review теж змушує людину подивитися).
    """
    with open(labels_csv, encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    latest = {}
    for f in sorted(glob.glob(str(Path(runs_dir) / "*.json"))):
        latest[_run_name(f)] = f                 # сортування за часом: лишається найновіший
    rows, tot = [], dict(tp=0, fp=0, fn=0, tn=0)
    for run in dict.fromkeys(l["run"] for l in labels):
        if run not in latest:
            continue
        d = json.loads(Path(latest[run]).read_text(encoding="utf-8"))
        pred = {}
        for r in d["results"]:
            pred.setdefault(r["id"], r["status"])
        c = dict(tp=0, fp=0, fn=0, tn=0)
        for l in (l for l in labels if l["run"] == run):
            p = pred.get(l["id"])
            if p is None:
                continue
            flagged = p in PROBLEM or p == "review"
            problem = l["truth"].strip() in PROBLEM
            c["tp" if flagged and problem else "fp" if flagged else "fn" if problem else "tn"] += 1
        for k in tot:
            tot[k] += c[k]
        rows.append({"run": run, "file": Path(latest[run]).name, **c})
    rows.append({"run": "РАЗОМ", "file": "", **tot})
    print("| Робота | Питань | Проблем за еталоном | Знайдено | Пропущено | Хибні тривоги | Recall | Precision |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        n = r["tp"] + r["fp"] + r["fn"] + r["tn"]
        rec = f"{r['tp'] / (r['tp'] + r['fn']):.2f}" if r["tp"] + r["fn"] else "—"
        pre = f"{r['tp'] / (r['tp'] + r['fp']):.2f}" if r["tp"] + r["fp"] else "—"
        r.update(n=n, recall=rec, precision=pre)
        print(f"| {r['run']} | {n} | {r['tp'] + r['fn']} | {r['tp']} | {r['fn']} | {r['fp']} | {rec} | {pre} |")
    return rows
