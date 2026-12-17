"""Прогін 10 тестових промптів (quality_prompts.txt) через застосунок і запис відповідей у CSV.

Використовує той самий запит, що й cards.py (системний промпт, приклад, JSON-схема, параметри).

Приклад:
    python run_quality.py --base-url http://localhost:8081/v1 --model qwen3-4b-instruct \
        --label after --output ../demo/quality_responses.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cards

PROMPTS_FILE = Path(__file__).resolve().parent / "quality_prompts.txt"
FIELDS = ["label", "runtime", "model", "prompt_id", "prompt", "n_cards", "cards", "note",
          "completion_tokens", "seconds", "error"]


def render(result: dict) -> str:
    return "\n".join(f"П: {c['question']} | В: {c['answer']}" for c in result["cards"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Якісна перевірка відповідей застосунку")
    parser.add_argument("--base-url", default=cards.BASE_URL)
    parser.add_argument("--model", default=cards.MODEL)
    parser.add_argument("--runtime", default="", help="підпис рантайму для таблиці, напр. llama.cpp Vulkan")
    parser.add_argument("--label", required=True, help="мітка запуску: before / after")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent.parent / "demo" / "quality_responses.csv"))
    args = parser.parse_args()

    prompts = [p.strip() for p in PROMPTS_FILE.read_text(encoding="utf-8").splitlines() if p.strip()]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists() or out.stat().st_size == 0
    with out.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, prompt in enumerate(prompts, start=1):
            row = {"label": args.label, "runtime": args.runtime, "model": args.model, "prompt_id": i, "prompt": prompt}
            try:
                result, stats = cards.request_cards(prompt, base_url=args.base_url, model=args.model)
                row.update(n_cards=len(result["cards"]), cards=render(result), note=result["note"],
                           completion_tokens=stats["completion_tokens"], seconds=stats["seconds"], error="")
            except cards.AppError as exc:
                row.update(n_cards=0, cards="", note="", completion_tokens="", seconds="", error=str(exc))
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(prompts)}] карток: {row['n_cards']}, {row['seconds']} с {row['error']}")
    print(f"Відповіді дописано в {out}")


if __name__ == "__main__":
    main()
