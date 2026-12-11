"""The starter config written by ``logcascade init``."""

STARTER_CONFIG = """\
# logcascade config. Full reference: https://github.com/ProudStone-576/log-classification-nlp/blob/main/docs/configuration.md
version: 1

# Label for logs that no stage could classify.
unclassified_label: Unclassified

stages:
  # Stage 1: fixed patterns. Free and instant: put your most common logs here.
  rules:
    type: regex
    rules:
      - pattern: 'User \\w+ logged (in|out)'
        label: User Action
      - pattern: '^Backup (started|completed|ended)'
        label: System Notification
      - pattern: '(failed|invalid) (login|password)'
        label: Security Alert
        flags: [IGNORECASE]

  # Stage 2 (optional): embeddings + a small trained model. Needs
  #   pip install 'logcascade[embedding]'
  # and a classifier trained on your labelled logs (saved with joblib).
  # embedding:
  #   type: embedding
  #   classifier: models/log_classifier.joblib
  #   model: all-MiniLM-L6-v2
  #   threshold: 0.5

  # Stage 3: a language model, for whatever the cheaper stages could not label.
  # Ollama runs locally (https://ollama.com), so logs never leave your machine:
  #   ollama pull llama3.2
  # For a hosted model use provider: openai, anthropic or groq, install the
  # matching extra (pip install 'logcascade[openai]') and set its API key in
  # the environment (OPENAI_API_KEY, ANTHROPIC_API_KEY or GROQ_API_KEY).
  llm:
    type: llm
    provider: ollama
    model: llama3.2
    temperature: 0
    labels:
      Error: something failed
      Security Alert: possible attack or suspicious access
      User Action: something a user did
      System Notification: routine event reported by the system

# Stages to try, in order, for every log.
pipeline: [rules, llm]

# Optional: a different pipeline for logs from particular sources.
# routes:
#   - source: LegacyCRM          # or a list: [LegacyCRM, OldBilling]
#     pipeline: [llm]
#   - source_pattern: 'payments-.*'
#     pipeline: [rules]
"""
