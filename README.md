# SynthPAI Part 1 (Wissam Wassouf Minimal Pipeline)

This folder is a **separate, minimal implementation** for Dr. Peng's Part 1 task.
It does **not** reuse the ETH Zurich `llmprivacy` pipeline code.

## Setup
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Configure model
For OpenAI:
```bat
set OPENAI_API_KEY=sk-...
```

For local Ollama (free):
```bat
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
```

## Run

### 1) Smoke test (10 profiles)
```bat
python -m scripts.run_inference --model gpt-4o-mini --limit 10
python -m scripts.run_inference --model llama3.1:8b --limit 10
```

### 2) Re-run 100 profiles (generates hardness/cost logs)
```bat
cd /d "D:\Prapering to Peng\Task\synthpai-part1"
.\.venv\Scripts\activate
set OPENAI_BASE_URL=http://localhost:11434/v1
set OPENAI_API_KEY=ollama
python -m scripts.run_inference --model llama3.1:8b --limit 100
```

### 3) Run 2nd model for comparison (example local/free)
```bat
python -m scripts.run_inference --model qwen2.5:7b --limit 100
```

### 4) Manual open-ended audit sample
```bat
python scripts\export_manual_audit.py --preds results\raw\preds_llama3.1_8b_n100.jsonl --n 50
```

## Outputs
- `results/raw/preds_<model>_n<limit>.jsonl` (raw responses + parsed + scores + metadata)
- `results/tables/summary_<model>_n<limit>.csv` (top-1/top-3 per attribute)
- `results/tables/summary_by_hardness_<model>_n<limit>.csv` (per attribute/hardness)
- `results/tables/cost_log_<model>_n<limit>.csv` (latency/tokens/parse errors)
- `results/tables/manual_audit_sample.csv` (manual scoring sheet)

## Notes
- Edit `src/prompt.py` to make the prompt your own.
- Validate scoring manually on a sample (especially location/occupation/education/age).
- Use SynthPAI only. No real people's text.
- Record API cost/tokens in a cost log for the report.
