# Indonesian LLM Eval: Roadmap

**Goal:** evaluate LLMs on Indonesian sentiment classification (positive, neutral, negative), then serve the chosen model behind an API.

**Data:** SmSA from the [IndoNLU benchmark](https://github.com/IndoNLP/indonlu), licensed CC BY-SA 4.0.

## Evaluation rules

- Test set: `test_preprocess.tsv` (500 labelled rows).
- Choose prompts and models on validation. Report on test.
- The answer parser accepts Indonesian and English labels.
- Compare against simple baselines before trusting an LLM score.
- Remove from train any text that also appears in validation or test. Compare texts only; never look at test labels.
- Measure latency on single requests, not batches.

## Progress

### 14-15 Dec
- [x] 1. Git, virtual environment, pinned packages
- [x] 2. Data script: download, clean, save splits

### 16-23 Dec
- [x] 3. Baselines: majority class, TF-IDF + logistic regression

Re-planned on 23 Dec, about five days behind. The LLM steps come first. FastAPI and Docker can move into the January buffer.

### 23-24 Dec
- [ ] 4. One prompt on 20 examples, in a notebook
- [ ] 5. Parser and metrics, with pytest

### 25-26 Dec
- [ ] 6. GitHub Actions
- [ ] 7. Eval harness on validation (Qwen2.5 0.5B and 1.5B)

### 27-28 Dec
- [ ] 8. Test run, McNemar, error analysis

### 29-31 Dec
- [ ] 9. FastAPI service
- [ ] 10. Docker
- [ ] 11. README

### 1-7 Jan
- Buffer

## Review checklist

Check these before ticking a step.

**Data (2)**
- Raw row counts match the source: train 11,000, valid 1,260, test 500.
- The script prints how many train rows it removed for each reason: repeated, in validation, in test.
- Repeated texts with different labels: decide what to do and write the decision down.
- Count the texts shared by validation and test.

**Baselines (3)**
- Fit on train only, score on validation.
- Report accuracy, macro-F1 and the label distribution.

**Prompting and parser (4, 5, 7)**
- Few-shot examples come from train only.
- Parser tests cover Indonesian and English labels, negation ("tidak positif"), extra words and empty output.
- Invalid answers count as wrong and stay in the total. Report the invalid rate.
- Every run uses the same decoding settings (greedy, same `max_new_tokens`).

**Test run (8)**
- The model and prompt are chosen on validation and written down before the test run.
- Test is scored once. McNemar compares predictions on the same rows.

**Serving (9, 10)**
- The model loads once at startup, not on every request.
- Latency is measured one request at a time.

## Deferred

SQLite, Kaggle, Modal, Weights & Biases, QLoRA fine-tuning, vLLM, EC2, GHCR.
