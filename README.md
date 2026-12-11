# logcascade

**Classify log messages cheaply.** logcascade tries the cheapest method first
and only falls back to an expensive one when it has to:

```
log ──► 1. rules (regex) ──► 2. embedding model ──► 3. LLM ──► Unclassified
         free, instant        fast, runs locally     slow, may cost money
```

Most logs in a real system repeat the same few shapes, so rules and a small
model handle almost all of them. The LLM only sees the rare, odd ones. You get
LLM-quality coverage at a fraction of the cost and latency.

- **Configured in one YAML file**: your categories, your rules, your models.
- **Any LLM**: OpenAI, Anthropic, Groq, any OpenAI-compatible server, or
  **Ollama running locally** so logs never leave your machine.
- **Honest results**: every label says which stage produced it and how sure
  it was. Unsure answers fall through instead of guessing.
- **Light**: the core needs only PyYAML. Model libraries are optional extras.

> Status: alpha (v0.1). The API may still change before 1.0.

## Install

```bash
pip install logcascade                  # rules + LLM via Ollama
pip install 'logcascade[embedding]'     # + sentence-transformers stage
pip install 'logcascade[openai]'        # or [anthropic], [groq], [all]
```

Requires Python 3.9+.

## Quick start

**1. Create a config**

```bash
logcascade init          # writes logcascade.yaml
```

```yaml
version: 1
stages:
  rules:
    type: regex
    rules:
      - pattern: 'User \w+ logged (in|out)'
        label: User Action
      - pattern: '(failed|invalid) (login|password)'
        label: Security Alert
        flags: [IGNORECASE]
  llm:
    type: llm
    provider: ollama        # or openai / anthropic / groq
    model: llama3.2
    labels:
      Error: something failed
      Security Alert: possible attack or suspicious access
      User Action: something a user did
pipeline: [rules, llm]
```

**2. Classify a file**

```bash
logcascade classify logs.csv -o labelled.csv --details
```

```
log_message,label,label_stage,label_confidence
User alice logged in,User Action,rules,1.0
Invalid password for root,Security Alert,rules,1.0
Payment service timed out after 30s,Error,llm,
Classified 3 logs (rules 2, llm 1)
```

CSV, JSON Lines (`.jsonl`) and plain text (one log per line) are supported;
use `-` to read from standard input.

**3. Or use it from Python**

```python
from logcascade import LogClassifier

clf = LogClassifier.from_config("logcascade.yaml")

label = clf.classify("User alice logged in")
print(label.name, label.stage, label.confidence)   # User Action rules 1.0

# Many at once: each stage gets one batch, so embedding models run fast.
labels = clf.classify_batch(messages, sources=sources)
```

## The three stages

| Stage | Good for | Cost | Confidence |
| --- | --- | --- | --- |
| `regex` | Logs that always look the same | Free | `1.0` on a match |
| `embedding` | The bulk of varied logs, once you have labelled examples | Cheap, local | Model probability; below `threshold` the log falls through |
| `llm` | Rare or new kinds of logs | Slow, may cost money | `None` (LLMs don't give reliable probabilities) |

A stage either returns a label or passes the log on. If no stage answers, the
log is labelled `Unclassified` (configurable).

The **LLM stage** only accepts answers that are one of your labels, so a
confused model, or a log line written to manipulate it, cannot invent new
categories. Calls are retried with backoff; if they keep failing the log is
passed on (or, with `on_error: raise`, an error is raised).

## Routing by source

Send logs from some sources through a different pipeline, for example a
legacy system whose logs only an LLM can make sense of:

```yaml
pipeline: [rules, embedding]
routes:
  - source: LegacyCRM
    pipeline: [llm]
  - source_pattern: 'payments-.*'
    pipeline: [rules, llm]
```

```python
clf.classify("Case escalation for ticket 7324 failed", source="LegacyCRM")
```

## Privacy

Nothing leaves your machine unless you choose a hosted LLM provider. With
`provider: ollama` (or no LLM stage at all) everything runs locally. When you
do use a hosted provider, only logs that the rules and embedding model could
not classify are sent, and messages longer than `max_message_chars` are cut.

## Write your own stage

```python
from logcascade import LogClassifier, RegexStage, Stage

class KeywordStage(Stage):
    def classify(self, message):
        if "OutOfMemory" in message:
            return self._label("Resource Usage", confidence=1.0)
        return None   # pass it on

clf = LogClassifier(stages={
    "oom": KeywordStage(),
    "rules": RegexStage([(r"^Backup completed", "System Notification")]),
})
clf.classify("java.lang.OutOfMemoryError in worker-3")
# Label(name='Resource Usage', stage='oom', confidence=1.0)
```

You can also plug in any LLM by subclassing `logcascade.LLMProvider` and
passing it as `LLMStage(labels, provider=MyProvider())`.

## Documentation

- [Configuration reference](docs/configuration.md): every option
- [Example: the CRM logs pipeline](examples/crm/): all three stages and routing
- [Roadmap](ROADMAP.md): training, template mining, streaming and more
- [Changelog](CHANGELOG.md)

## Contributing

Contributions are welcome: new stages, providers, input formats, docs and bug
reports. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
