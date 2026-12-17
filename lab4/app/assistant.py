"""CLI study-card assistant using a local OpenAI-compatible endpoint."""
from __future__ import annotations
import json, os, sys, urllib.error, urllib.request

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
MODEL = os.getenv("LOCAL_MODEL", "lab4-assistant")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "384"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
SYSTEM = (
    "/no_think\nТи — українськомовний навчальний асистент. Перетвори надані нотатки на "
    "короткі картки формату Питання — Відповідь. Використовуй лише факти з нотаток. "
    "Якщо нотаток недостатньо, прямо скажи про це. Не вигадуй посилань або фактів."
)

def stream_cards(notes: str) -> None:
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": notes}],
        "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "reasoning_effort": "none", "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions", data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                value = line[6:]
                if value == "[DONE]":
                    break
                try:
                    delta = json.loads(value)["choices"][0].get("delta", {}).get("content", "")
                except (ValueError, KeyError, IndexError, TypeError):
                    continue
                print(delta, end="", flush=True)
        print()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        if exc.code == 404:
            print(f"Помилка: endpoint або модель не знайдені. Перевірте LOCAL_MODEL. {detail}", file=sys.stderr)
        else:
            print(f"Помилка локального сервера HTTP {exc.code}: {detail}", file=sys.stderr)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Не вдалося під'єднатися до {BASE_URL}: {exc}. Запустіть рантайм і завантажте модель.", file=sys.stderr)

def main() -> None:
    print(f"Навчальні картки · модель {MODEL} · вихід: exit")
    while True:
        try:
            notes = input("\nВставте нотатки: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершено.")
            return
        if notes.lower() in {"exit", "quit", "вихід"}:
            return
        if not notes:
            print("Введіть текст нотаток або 'вихід'.")
            continue
        print("Картки: ", end="", flush=True)
        stream_cards(notes)

if __name__ == "__main__":
    main()
