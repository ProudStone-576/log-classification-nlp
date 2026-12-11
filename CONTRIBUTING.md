# Contributing to logcascade

Thanks for helping! Bug reports, docs fixes, new stages, providers and input
formats are all welcome. For anything large, please open an issue first so we
can agree on the approach.

## Set up

```bash
git clone https://github.com/ProudStone-576/log-classification-nlp
cd log-classification-nlp
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

## Before you open a pull request

```bash
pytest                                  # tests
ruff check src tests                    # lint
ruff format src tests                   # format
```

CI runs the same checks on Python 3.9 to 3.13 and on Linux, macOS and Windows.

## Guidelines

- **Keep the core light.** The base install depends only on PyYAML. Libraries
  for a stage or provider go in an optional extra in `pyproject.toml` and are
  imported lazily, raising `MissingDependencyError` when missing.
- **No network in tests.** Use fakes (see `tests/conftest.py`) or a local
  server, as `tests/test_providers.py` does for Ollama.
- **Errors should help.** Config errors name the key (`stages.llm.model`) and
  say what is allowed.
- **Python 3.9 compatible.** Use `from __future__ import annotations` and
  `typing.Optional` / `List` in runtime code.
- Add a line to `CHANGELOG.md` under "Unreleased" for user-visible changes.

## Adding an LLM provider

1. Subclass `_ConfiguredProvider` in `src/logcascade/providers.py` and
   implement `complete(prompt, system)`.
2. Register it in `PROVIDERS` and add an extra in `pyproject.toml`.
3. Test it with a fake SDK module, like the OpenAI tests do.
4. Document it in `docs/configuration.md`.

## Good first issues

Look for issues labelled
[`good first issue`](https://github.com/ProudStone-576/log-classification-nlp/labels/good%20first%20issue),
or pick an unchecked item in the [roadmap](ROADMAP.md).
