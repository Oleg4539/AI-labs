"""Крок 5. Звіт у Markdown + JSON-лог запуску."""
from __future__ import annotations

ICON = {"done": "✅", "partial": "🟡", "missing": "❌", "review": "❔"}
NAME = {"done": "виконано", "partial": "частково", "missing": "не виконано", "review": "перевірити вручну"}


def _esc(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def render(lab: str, spec: str, structure, extras, scan, results, meta) -> str:
    L = [f"# Перевірка `{lab}` за методичкою `{spec}`", "",
         f"Модель: `{meta['model']}` · час: {meta['seconds']:.0f} с · LLM-викликів: {meta['llm']['calls']} · "
         f"токенів: {meta['llm']['prompt_tokens'] + meta['llm']['completion_tokens']}", ""]
    counts = {k: sum(1 for r in results if r["status"] == k) for k in ICON}
    miss_files = [s for s in structure if not s["ok"]]
    bad_nb = [n for n in scan.notebooks if n.unexecuted or n.errors or n.placeholders]
    L += ["## Підсумок", "", "| Показник | Значення |", "|---|---|",
          f"| Обов'язкові файли | {len(structure) - len(miss_files)}/{len(structure)} на місці |",
          f"| Зайві файли поза структурою | {len(extras)} |",
          f"| Ноутбуки з проблемами | {len(bad_nb)}/{len(scan.notebooks)} |"]
    for k in ICON:
        L.append(f"| {ICON[k]} {NAME[k]} | {counts[k]} |")
    L.append("")

    L += ["## 1. Структура файлів", "", "| Шлях з методички | Стан |", "|---|---|"]
    for s in structure:
        L.append(f"| `{s['path']}` | {'✅' if s['ok'] else '❌ немає'} |")
    if extras:
        L += ["", f"Зайві файли ({len(extras)}), яких методичка не вимагає:", ""]
        L += [f"- `{e}`" for e in extras[:30]]
        if len(extras) > 30:
            L.append(f"- ... ще {len(extras) - 30}")
    L.append("")

    L += ["## 2. Стан ноутбуків", "", "| Ноутбук | Клітинок коду | Не виконано | З помилкою | Заглушки «...» |",
          "|---|---|---|---|---|"]
    for n in scan.notebooks:
        errs = ", ".join(f"#{c} {e}" for c, e in n.errors[:3]) or "—"
        ph = ", ".join(f"#{c}" for c in n.placeholders[:5]) or "—"
        L.append(f"| `{n.path}` | {n.code_cells} | {n.unexecuted or '—'} | {errs} | {ph} |")
    L.append("")

    L += ["## 3. Вимоги методички", "", "| # | Пункт | Вимога | Стан | Де знайдено | Коментар |",
          "|---|---|---|---|---|---|"]
    order = {"missing": 0, "partial": 1, "review": 2, "done": 3}
    for r in sorted(results, key=lambda r: (order[r["status"]], r["n"])):
        L.append(f"| {r['n']} | {_esc(r['id'])} | {_esc(r['text'][:120])} | {ICON[r['status']]} {NAME[r['status']]} | "
                 f"{_esc(r['location'])} | {_esc(r['comment'][:200])} |")
    L += ["", "_Звіт згенеровано автоматично. ❔ і 🟡 варто переглянути вручну: це сигнал, а не вирок._", ""]
    return "\n".join(L)
