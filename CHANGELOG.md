# Changelog

All notable changes are listed here. The project follows
[Semantic Versioning](https://semver.org/); before 1.0, minor versions may
include breaking changes.

## Unreleased

## 0.1.0

First release as a reusable library (the project was previously a
prototype tied to one dataset).

- `LogClassifier` with a cascade of stages, per-source routes, and
  `classify` / `classify_batch`.
- Stages: `regex`, `embedding` (sentence-transformers + a scikit-learn
  classifier), `llm`.
- LLM providers: Ollama (local, no extra dependencies), OpenAI and
  OpenAI-compatible servers, Anthropic, Groq. Answers are checked against the
  allowed labels; calls are retried with backoff.
- YAML / JSON config with strict validation.
- `logcascade` CLI: `init`, `validate`, `classify` for CSV, JSON Lines and
  plain text.
- Results report the stage that produced each label and its confidence.
