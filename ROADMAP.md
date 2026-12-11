# Roadmap: logclassify

The goal: turn this project into **`logclassify`**, an open-source Python
library that any developer can install and use to classify *their own* logs.

```bash
pip install logclassify
```

```python
from logclassify import LogClassifier

clf = LogClassifier.from_config("logclassify.yaml")
clf.classify("ModernCRM", "IP 192.168.1.4 blocked due to potential attack")
# -> Label(name="Security Alert", stage="embedding", confidence=0.93)
```

## The idea

Logs are classified in **stages, cheapest first**. A log only goes to a more
expensive stage if the cheaper one can't handle it:

1. **Rules (regex)**: free and instant. For logs that always look the same.
2. **Embeddings + small model**: fast and cheap. Handles most logs.
3. **LLM**: slow and costs money. Only for rare or hard logs.

Users decide the categories, rules, models and routing in one YAML file,
with no code changes.

## What exists today

A working prototype of this pipeline, but tied to one dataset:

- regex rules, categories and the `LegacyCRM` routing are hard-coded
- the LLM stage only works with Groq and needs an API key just to import
- there's no package, no tests, no license and no install instructions
- the README describes TF-IDF, which the code no longer uses

---

## v0.1: Usable by anyone

Make it installable, configurable and safe to depend on.

- [ ] Package layout (`src/logclassify/`) with `pyproject.toml`
- [ ] `LogClassifier` class as the single entry point
- [ ] YAML config: categories, regex rules, routing rules, thresholds, models
- [ ] Each result says **which stage** labelled it and **how confident** it was
- [ ] LLM stage loads lazily: no API key needed unless it is used
- [ ] LLM providers: OpenAI, Anthropic, Groq, and **Ollama (local, free)**
- [ ] LLM answers checked against the allowed categories
- [ ] CLI: `logclassify classify input.csv -o output.csv`
- [ ] Tests (pytest, LLM mocked) and GitHub Actions CI (ruff + tests)
- [ ] MIT license, new README with quickstart, `CONTRIBUTING.md`
- [ ] Publish to PyPI

## v0.2: Train it on your own logs

Help users build a classifier for their system, even with no labelled data.

- [ ] `logclassify train`: train the embedding-stage model from a labelled CSV
      (replaces the notebook)
- [ ] **Auto-labelling**: an LLM labels a sample of unlabelled logs, the user
      reviews them, and the result becomes training data
- [ ] **Template mining** (Drain algorithm): find repeated log shapes and
      suggest regex rules automatically
- [ ] `logclassify evaluate`: accuracy per category, plus how many logs each
      stage handled and what the LLM calls cost
- [ ] Save and load a trained classifier as one folder (config + model)

## v0.3: Plug into real systems

Meet logs where they already are.

- [ ] Input parsers: plain text, JSON lines, syslog, Apache/Nginx, CSV
- [ ] Streaming mode: read from stdin / tail a file and label logs as they arrive
- [ ] Batch speed-ups: embed many logs at once, cache repeated messages
- [ ] Small REST server (`logclassify serve`, FastAPI) with a Docker image
- [ ] Integration examples: Python `logging` handler, Fluent Bit / Vector

## v0.4: Community and trust

- [ ] Benchmarks on public datasets (Loghub: HDFS, BGL, OpenStack) published
      in the docs, comparing stages on accuracy, speed and cost
- [ ] Pretrained starter models on Hugging Face
- [ ] Docs site (MkDocs) with guides and an API reference
- [ ] Hugging Face Space demo: paste logs, see labels
- [ ] "Good first issue" labels, issue templates, changelog, versioned releases

---

## Principles

- **Cheap by default.** Rules and small models first; the LLM is a fallback.
- **Private by default.** Everything runs locally unless the user picks a
  hosted LLM.
- **Config over code.** New log formats should need a YAML change, not a fork.
- **Honest results.** Every label says which stage produced it and how sure it
  is; low confidence returns `Unclassified` rather than a guess.
