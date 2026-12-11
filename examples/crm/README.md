# Example: CRM and HR system logs

This is the original prototype this project grew out of, rebuilt as a
logcascade config. It shows all three stages and source routing:

- **rules** catch fixed messages such as `User User123 logged in.`
- **embedding** labels everything else as one of `Critical Error`, `Error`,
  `HTTP Status`, `Resource Usage` or `Security Alert`
- logs from **LegacyCRM** go straight to the **LLM**, because there were too
  few labelled examples to train on (`Workflow Error`, `Deprecation Warning`)

![Prototype architecture](architecture.png)

## Run it

```bash
pip install 'logcascade[embedding,groq]'
export GROQ_API_KEY=...          # or switch the llm stage to provider: ollama
cd examples/crm
logcascade classify sample_logs.csv --details
```

## Files

| File | What |
| --- | --- |
| `logcascade.yaml` | The config |
| `log_classifier.joblib` | Logistic regression trained on `all-MiniLM-L6-v2` embeddings. Saved with scikit-learn 1.6; newer versions load it with a version warning. |
| `sample_logs.csv` | Ten sample logs from different sources |
| `training/` | The notebook and synthetic dataset used to train the classifier |
