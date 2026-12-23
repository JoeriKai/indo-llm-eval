# indo-llm-eval

Indonesian sentiment classification and evaluation pipeline focused on leakage-free data preparation, reproducible baselines, and LLM/model benchmarking.

## Project Structure

- `src/` — Data loading, deduplication/leakage checks, and baseline/model scripts
- `tests/` — Unit tests (`pytest`) for data and pipeline invariants
- `docs/PLAN.md` — Phased roadmap, leakage rules, and review checklists
- `requirements.txt` — Python dependencies

## Setup & Verification

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.data
python -m src.baseline
python -m pytest
ruff check .
```