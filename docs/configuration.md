# Configuration reference

A logcascade config is a YAML (or `.json`) file. Unknown keys are rejected so
typos are caught immediately, and every error names the key it is about, for
example `stages.llm.temperature: must be a number`.

Check a config without loading any model:

```bash
logcascade validate logcascade.yaml
```

Relative file paths (such as an embedding `classifier`) are resolved from the
folder that holds the config file.

## Top level

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `version` | no | `1` | Config format version. Only `1` exists. |
| `stages` | **yes** | | Named stages (see below). The name is what results report as `stage`. |
| `pipeline` | no | all stages, in order | Stage names to try, in order, for logs no route matches. |
| `routes` | no | `[]` | Per-source pipelines (see below). |
| `unclassified_label` | no | `Unclassified` | Label for logs no stage could classify. |

## `regex` stage

```yaml
rules:
  type: regex
  rules:
    - pattern: 'User \w+ logged (in|out)'
      label: User Action
    - pattern: 'disk (full|quota)'
      label: Resource Usage
      flags: [IGNORECASE]
```

| Key | Required | Meaning |
| --- | --- | --- |
| `rules` | **yes** | List of rules, tried in order. The first match wins. |
| `rules[].pattern` | **yes** | Python regular expression, matched anywhere in the message (`re.search`). Anchor with `^` / `$` to match the start / end. |
| `rules[].label` | **yes** | Label given on a match. |
| `rules[].flags` | no | Any of `IGNORECASE`, `MULTILINE`, `DOTALL`, `VERBOSE`, `ASCII`. |

Tip: write patterns in single quotes in YAML so backslashes are kept as-is.

A match has confidence `1.0`.

## `embedding` stage

Needs `pip install 'logcascade[embedding]'`.

```yaml
embedding:
  type: embedding
  classifier: models/log_classifier.joblib
  model: all-MiniLM-L6-v2
  threshold: 0.5
```

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `classifier` | **yes** | | A fitted scikit-learn classifier (anything with `predict_proba` and `classes_`) saved with `joblib.dump`, trained on embeddings from the same `model`. **Only load files you trust**: joblib files can run code when loaded. |
| `model` | no | `all-MiniLM-L6-v2` | sentence-transformers model name or local path. |
| `threshold` | no | `0.5` | Minimum probability of the top class. Below it the log falls through to the next stage. |
| `device` | no | auto | `cpu`, `cuda`, `mps`, ... |

Confidence is the top class probability. Both models load on first use.
`examples/crm/training/log_classification.ipynb` shows how a classifier is
trained; a `logcascade train` command is planned (see the roadmap).

## `llm` stage

```yaml
llm:
  type: llm
  provider: ollama
  model: llama3.2
  temperature: 0
  labels:
    Workflow Error: a business process step failed
    Deprecation Warning: a feature is retired or will be removed
```

| Key | Required | Default | Meaning |
| --- | --- | --- | --- |
| `provider` | **yes** | | `ollama`, `openai`, `anthropic` or `groq`. |
| `model` | **yes** | | Model name for that provider. |
| `labels` | **yes** | | Allowed categories: a list of names, or a mapping of name to a short description that is shown to the model. |
| `temperature` | no | provider default | Sampling temperature. `0` gives the most consistent answers. |
| `max_tokens` | no | provider default (Anthropic: 1024) | Reply length limit. Leave room for reasoning models that "think" first. |
| `timeout` | no | `60` | Seconds per call. |
| `max_retries` | no | `2` | Extra attempts after a failed call, with exponential backoff. |
| `retry_delay` | no | `1.0` | Seconds before the first retry; doubles each time. |
| `on_error` | no | `skip` | When every attempt fails: `skip` passes the log on and logs a warning, `raise` stops with an error. |
| `max_message_chars` | no | `4000` | Longer messages are cut to this length before sending. |
| `api_key_env` | no | provider's usual variable | Name of the environment variable holding the API key. Never put keys in the config. |
| `base_url` | no | provider default | Custom endpoint, e.g. an OpenAI-compatible server (vLLM, LM Studio) or a remote Ollama. |
| `prompt` | no | built-in | Prompt template. Must contain `{labels}` and `{message}`; may contain `{example}` (the first label). |
| `system` | no | built-in | System prompt. `""` sends none. |

API keys are read from the environment: `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GROQ_API_KEY` by default. Ollama needs no key; its
address comes from `base_url`, else `OLLAMA_HOST`, else
`http://localhost:11434`.

The model is asked to answer inside `<category></category>` tags. Its answer
is accepted only if it names one of `labels` (case-insensitive); anything else,
including `Unclassified`, passes the log on. `<think>` blocks from reasoning
models are ignored. LLM labels have confidence `None`.

The log text is wrapped in `<log>` tags and the default system prompt tells
the model to treat it as data. Because only your labels are accepted, a log
line crafted to manipulate the model can at worst pick the wrong one of your
labels.

## Routes

```yaml
routes:
  - source: LegacyCRM                # exact source name
    pipeline: [llm]
  - source: [BillingV1, BillingV2]   # any of several
    pipeline: [rules, llm]
  - source_pattern: 'payments-.*'    # regex that must match the whole source
    pipeline: [rules]
```

Routes are checked in order and the first match wins. Logs with no source, or
whose source matches no route, use the top-level `pipeline`. A route may give
both `source` and `source_pattern`; it matches if either does.

The source is the `source` column (CSV) or key (JSON Lines) in the CLI, and
the `source=` argument in Python.

## Command line

```
logcascade init [PATH] [--force]
logcascade validate [CONFIG]
logcascade classify INPUT [-c CONFIG] [-o OUTPUT] [-f csv|jsonl|text]
                    [--message-column NAME] [--source-column NAME]
                    [--label-column NAME] [--details] [--batch-size N] [-q]
```

- `INPUT` / `-o` accept `-` for standard input / output (the default output).
- The format is guessed from the extension: `.csv`, `.jsonl` / `.ndjson`,
  anything else is plain text with one log per line.
- `--details` adds `<label>_stage` and `<label>_confidence` columns.
- `-v` (before the command) logs retries and other progress.
- Exit codes: `0` success, `1` error, `2` invalid config.
