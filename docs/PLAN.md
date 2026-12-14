# Indonesian LLM Eval: Roadmap

**Goal:** evaluate LLMs on Indonesian sentiment classification (positive, neutral, negative), then serve the chosen model behind an API.

**Data:** SmSA from the [IndoNLU benchmark](https://github.com/IndoNLP/indonlu), licensed CC BY-SA 4.0.

## Evaluation rules

- Test set: `test_preprocess.tsv` (500 labelled rows).
- Choose prompts and models on validation. Report on test.
- The answer parser accepts Indonesian and English labels.
- Compare against simple baselines before trusting an LLM score.
- Remove from train any text that also appears in validation.
- Measure latency on single requests, not batches.

## Progress

### 14-15 Dec
- [ ] 1. Git, virtual environment, pinned packages
- [ ] 2. Data script: download, clean, save splits

### 16-17 Dec
- [ ] 3. Baselines: majority class, TF-IDF + logistic regression
- [ ] 4. One prompt on 20 examples, in a notebook

### 18-19 Dec
- [ ] 5. Parser and metrics, with pytest
- [ ] 6. GitHub Actions

### 20-23 Dec
- [ ] 7. Eval harness on validation (Qwen2.5 0.5B and 1.5B)
- [ ] 8. Test run, McNemar, error analysis

### 24-26 Dec
- [ ] 9. FastAPI service
- [ ] 10. Docker

### 27-28 Dec
- [ ] 11. README

### 29-30 Dec
- Buffer

## Deferred

SQLite, Kaggle, Modal, Weights & Biases, QLoRA fine-tuning, vLLM, EC2, GHCR.
