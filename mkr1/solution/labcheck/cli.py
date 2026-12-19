"""Командний рядок.

    python -m labcheck extract specs/lab5.md
    python -m labcheck check --spec specs/lab5.md --lab E:/AI/lab5
    python -m labcheck check --spec specs/lab5.md --lab E:/AI/lab5 --no-llm   # без моделі
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

from . import __version__
from .judge import check_structure, judge_all
from .llm import LLM
from .report import render
from .scan import scan_lab
from .spec import extract, structure_paths
from .stats import evaluate, stats


def _llm(args) -> LLM | None:
    if args.no_llm:
        return None
    llm = LLM()
    if args.base_url:
        llm.base_url = args.base_url
    if args.model:
        llm.model = args.model
    if not llm.ping():
        print(f"! LLM за адресою {llm.base_url} не відповідає. Запустіть llama-server/Ollama "
              f"або додайте --no-llm (лише структура і стан ноутбуків).", file=sys.stderr)
        sys.exit(2)
    return llm


def cmd_extract(args):
    llm = _llm(args)
    data = extract(Path(args.spec), llm, cache=not args.fresh)
    for r in data["requirements"]:
        print(f"{r['n']:>3} {r['kind']:<8} {r['id']:<8} {r['text'][:90]}  {('-> ' + r['target']) if r['target'] else ''}")


def cmd_check(args):
    t0 = time.time()
    llm = _llm(args)
    spec = Path(args.spec)
    lab = Path(args.lab)
    print(f"[1/4] Вимоги з методички {spec.name}")
    data = extract(spec, llm, cache=not args.fresh)
    print(f"[2/4] Сканую {lab}")
    scan = scan_lab(lab)
    print(f"      файлів: {len(scan.files)}, ноутбуків: {len(scan.notebooks)}, фрагментів: {len(scan.chunks)}")
    structure, extras = check_structure(scan, structure_paths(spec.read_text(encoding='utf-8')))
    print("[3/4] Перевіряю вимоги")
    results = judge_all(scan, data["requirements"], llm, spec_text=spec.read_text(encoding="utf-8"), workers=args.workers)
    seconds = time.time() - t0
    meta = {"version": __version__, "model": llm.model if llm else "без LLM",
            "base_url": llm.base_url if llm else "", "seconds": seconds,
            "llm": llm.stats.as_dict() if llm else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}}
    md = render(args.name or lab.name, spec.name, structure, extras, scan, results, meta)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{stamp}_{args.name or lab.name}"
    (out_dir / f"{tag}.md").write_text(md, encoding="utf-8")
    log = {"started": stamp, "lab": str(lab), "spec": spec.name, **meta,
           "structure": structure, "extras": extras,
           "notebooks": [vars(n) for n in scan.notebooks], "results": results}
    (out_dir / f"{tag}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {k: sum(1 for r in results if r['status'] == k) for k in ('done', 'partial', 'missing', 'review')}
    print(f"[4/4] Готово за {seconds:.0f} с: {counts}. Звіт: {out_dir / (tag + '.md')}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="labcheck", description="Перевірка лаби на вимоги методички (локальна LLM).")
    p.add_argument("--base-url", help="OpenAI-сумісний ендпойнт, за замовч. $LABCHECK_BASE_URL або http://127.0.0.1:8081/v1")
    p.add_argument("--model", help="назва моделі, за замовч. $LABCHECK_MODEL")
    p.add_argument("--no-llm", action="store_true", help="лише детерміновані перевірки (fallback)")
    p.add_argument("--fresh", action="store_true", help="не брати вимоги з кешу, виділити заново")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="виділити вимоги з методички")
    e.add_argument("spec")
    e.set_defaults(func=cmd_extract)
    c = sub.add_parser("check", help="перевірити теку лаби")
    c.add_argument("--spec", required=True)
    c.add_argument("--lab", required=True)
    c.add_argument("--name", help="назва для звіту (за замовч. ім'я теки)")
    c.add_argument("--out", default="runs", help="тека для звітів і логів")
    c.add_argument("--workers", type=int, default=2, help="паралельних запитів до LLM (llama-server --parallel N)")
    c.set_defaults(func=cmd_check)
    st = sub.add_parser("stats", help="зведення всіх запусків у usage_log.csv")
    st.add_argument("runs", nargs="?", default="runs")
    st.set_defaults(func=lambda a: stats(a.runs))
    ev = sub.add_parser("eval", help="порівняти запуски з еталонними мітками (labels.csv: run,id,truth)")
    ev.add_argument("runs")
    ev.add_argument("labels_csv")
    ev.set_defaults(func=lambda a: evaluate(a.runs, a.labels_csv))
    args = p.parse_args(argv)
    args.func(args)
