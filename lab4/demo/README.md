# Демонстрація застосунку

- `test_scenarios.csv` — 10 тестових сценаріїв: очікуваний і фактичний результат, оцінка, історія виправлень.
- `scenario_runs.json` — сирі результати прогону сценаріїв фінальною версією застосунку (`app/run_scenarios.py`, Qwen3-4B-Instruct-2507 на llama.cpp Vulkan).
- `scenario_runs_v1.json`, `scenario_runs_v2.json` — ті самі сценарії на попередніх версіях промпту; на них видно помилки, описані в `test_scenarios.csv`.
- `quality_responses.csv` — відповіді на 10 промптів якості для трьох конфігурацій (before: Ollama CPU qwen3:1.7b; after: llama.cpp Vulkan qwen3-1.7b і qwen3-4b-instruct), з фінальним промптом застосунку.
- Відео роботи застосунку: `demo.mp4`.
