# Roadmap: logcascade

The goal: turn this project into **`logcascade`**, an open-source Python
library that any developer can install and use to classify *their own* logs.

```bash
pip install logcascade
```

```python
from logcascade import LogClassifier

clf = LogClassifier.from_config("logcascade.yaml")
clf.classify("IP 192.168.1.4 blocked due to potential attack", source="ModernCRM")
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

## Status

v0.1 is built: see [CHANGELOG.md](CHANGELOG.md). The package is called
`logcascade` because `logclassify` was already taken on PyPI.

---

## v0.1: Usable by anyone ✅

- [x] Package layout (`src/logcascade/`) with `pyproject.toml`
- [x] `LogClassifier` class as the single entry point
- [x] YAML config: categories, regex rules, routing rules, thresholds, models
- [x] Each result says **which stage** labelled it and **how confident** it was
- [x] LLM stage loads lazily: no API key needed unless it is used
- [x] LLM providers: OpenAI (and compatible servers), Anthropic, Groq, and **Ollama (local, free)**
- [x] LLM answers checked against the allowed categories; retries with backoff
- [x] CLI: `logcascade init | validate | classify` for CSV, JSON Lines and text
- [x] Tests (pytest, no network) and GitHub Actions CI (ruff, Python 3.9–3.13, Linux/macOS/Windows)
- [x] MIT license, new README, configuration reference, `CONTRIBUTING.md`
- [x] Release workflow for PyPI (trusted publishing)
- [ ] Publish 0.1.0 to PyPI (needs the one-time PyPI setup, then a `v0.1.0` tag)

## Where logcascade fits

logcascade is **not** another log platform. Elasticsearch, Splunk, Datadog and
Loki store, search and chart logs; Drain groups lines into templates. None of
them tells you *what a log means* in your own categories. logcascade does, and
plugs into them instead of competing:

- **vs Drain**: Drain finds shapes (`User <*> logged in`) but gives no
  meaning. logcascade uses Drain-style templates as a cache and labels each
  *template* once, so millions of lines cost a few hundred model calls.
- **vs ELK / Splunk / Datadog / Loki**: their pattern and ML features are
  locked to their platform, priced per GB, and don't know your categories.
  logcascade runs in front of any of them (as a Fluent Bit / Vector step) and
  adds a `label` field they can filter and alert on.

## v0.2: Train it on your own logs, and label templates not lines

Help users build a classifier for their system, even with no labelled data.

- [ ] **Template stage** (Drain3-style, `stage 0`): mask variables (IDs, IPs,
      numbers), group lines into templates, and remember each template's
      label. A repeated log shape is classified once, then answered from the
      cache instantly. This is the biggest speed and cost win.
- [ ] **Persistent template memory**: save learned templates and labels to
      disk so they survive restarts and can be reviewed and corrected
- [ ] `logcascade train`: train the embedding-stage model from a labelled CSV
      (replaces the notebook)
- [ ] **Auto-labelling**: an LLM labels a sample of unlabelled logs, the user
      reviews them, and the result becomes training data
- [ ] **Rule suggestions**: turn frequent, stable templates into regex rules
      automatically
- [ ] `logcascade evaluate`: accuracy per category, plus how many logs each
      stage handled and what the LLM calls cost
- [ ] Save and load a trained classifier as one folder (config + model)

## v0.3: Plug into real systems

Meet logs where they already are.

- [ ] Input parsers: plain text, JSON lines, syslog, Apache/Nginx, CSV
- [ ] Streaming mode: read from stdin / tail a file and label logs as they arrive
- [ ] Batch speed-ups: embed many logs at once, cache repeated messages
- [ ] Small REST server (`logcascade serve`, FastAPI) with a Docker image
- [ ] Integration examples: Python `logging` handler, Fluent Bit / Vector

## v0.4: Community and trust

- [ ] Benchmarks on public datasets (Loghub: HDFS, BGL, OpenStack) published
      in the docs, comparing logcascade with Drain-only, embedding-only and
      LLM-only on accuracy, speed and cost per million logs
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
