"""Прогін 10 тестових промптів через навчального асистента і запис відповідей у CSV.

Приклад:
    python app/run_quality.py --base-url http://localhost:11434/v1 --model qwen3:1.7b \
        --label before --output demo/quality_responses.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assistant import SYSTEM  # той самий системний промпт, що й у застосунку

PROMPTS_FILE = Path(__file__).resolve().parent / "quality_prompts.txt"
FIELDS = ["label", "model", "prompt_id", "prompt", "response", "completion_tokens", "seconds"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Якісна перевірка відповідей асистента")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True, help="мітка запуску, напр. before / after")
    parser.add_argument("--output", default="demo/quality_responses.csv")
    args = parser.parse_args()

    prompts = [p.strip() for p in PROMPTS_FILE.read_text(encoding="utf-8").splitlines() if p.strip()]
    client = OpenAI(base_url=args.base_url, api_key="local")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists() or out.stat().st_size == 0
    with out.open("a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, prompt in enumerate(prompts, start=1):
            start = time.perf_counter()
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=384,
                reasoning_effort="none",
                stream=False,
            )
            seconds = time.perf_counter() - start
            text = (resp.choices[0].message.content or "").strip()
            tokens = resp.usage.completion_tokens if resp.usage else None
            writer.writerow({"label": args.label, "model": args.model, "prompt_id": i, "prompt": prompt,
                             "response": text, "completion_tokens": tokens, "seconds": round(seconds, 2)})
            f.flush()
            print(f"[{i}/{len(prompts)}] {tokens} токенів, {seconds:.1f} с")
    print(f"Відповіді дописано в {out}")


if __name__ == "__main__":
    main()
