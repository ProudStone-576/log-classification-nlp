"""The ``logcascade`` command line tool."""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, TextIO, Tuple

from . import __version__
from .classifier import LogClassifier
from .errors import ConfigError, LogCascadeError
from .result import Label
from .template import STARTER_CONFIG

DEFAULT_CONFIG = "logcascade.yaml"
FORMATS = ("csv", "jsonl", "text")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="logcascade: %(levelname)s: %(message)s",
    )
    try:
        return int(args.func(args) or 0)
    except ConfigError as exc:
        print(f"logcascade: config error: {exc}", file=sys.stderr)
        return 2
    except (LogCascadeError, OSError, ValueError) as exc:
        print(f"logcascade: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="logcascade",
        description="Classify log messages: rules first, then models, then an LLM.",
    )
    parser.add_argument("--version", action="version", version=f"logcascade {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress and retries")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = sub.add_parser(
        "classify",
        help="label every log in a file",
        description="Label every log in a CSV, JSON Lines or plain-text file.",
    )
    run.add_argument("input", help="input file, or - for standard input")
    run.add_argument("-c", "--config", default=DEFAULT_CONFIG, help=f"config file (default: {DEFAULT_CONFIG})")
    run.add_argument("-o", "--output", default="-", help="output file (default: standard output)")
    run.add_argument(
        "-f",
        "--format",
        choices=FORMATS,
        help="input format; guessed from the file extension (csv, jsonl/ndjson, anything else is text)",
    )
    run.add_argument(
        "--message-column", default="log_message", help="column/key holding the log text (default: log_message)"
    )
    run.add_argument("--source-column", default="source", help="column/key holding the log source (default: source)")
    run.add_argument("--label-column", default="label", help="column/key to write the label to (default: label)")
    run.add_argument(
        "--details", action="store_true", help="also write which stage labelled each log and its confidence"
    )
    run.add_argument("--batch-size", type=int, default=256, help="logs classified per batch (default: 256)")
    run.add_argument("-q", "--quiet", action="store_true", help="do not print the summary")
    run.set_defaults(func=_cmd_classify)

    check = sub.add_parser("validate", help="check a config file without loading any model")
    check.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    check.set_defaults(func=_cmd_validate)

    init = sub.add_parser("init", help="write a starter config file")
    init.add_argument("path", nargs="?", default=DEFAULT_CONFIG)
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    init.set_defaults(func=_cmd_init)
    return parser


# -- commands ---------------------------------------------------------------


def _cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        raise LogCascadeError(f"{path} already exists; use --force to overwrite it")
    path.write_text(STARTER_CONFIG, encoding="utf-8")
    print(f"Wrote {path}. Edit it, then run: logcascade classify logs.csv -c {path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    classifier = LogClassifier.from_config(args.config)
    print(f"{args.config} is valid.")
    for name, stage in classifier.stages.items():
        print(f"  stage {name}: {stage!r}")
    print(f"  pipeline: {' -> '.join(classifier.pipeline)}")
    for route in classifier.routes:
        match = ", ".join(route.sources) or ""
        if route.source_pattern is not None:
            match = (match + ", " if match else "") + f"/{route.source_pattern.pattern}/"
        print(f"  route {match}: {' -> '.join(route.pipeline)}")
    return 0


def _cmd_classify(args: argparse.Namespace) -> int:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    classifier = LogClassifier.from_config(args.config)
    fmt = args.format or _guess_format(args.input)
    counts: Counter = Counter()

    with _open_in(args.input) as source, _open_out(args.output) as sink:
        if fmt == "csv":
            total = _run_csv(classifier, source, sink, args, counts)
        elif fmt == "jsonl":
            total = _run_jsonl(classifier, source, sink, args, counts)
        else:
            total = _run_text(classifier, source, sink, args, counts)

    if not args.quiet:
        parts = [f"{stage} {count}" for stage, count in counts.most_common()]
        print(f"Classified {total} logs ({', '.join(parts) or 'none'})", file=sys.stderr)
    return 0


# -- formats ------------------------------------------------------------------


def _run_csv(classifier: LogClassifier, source: TextIO, sink: TextIO, args: argparse.Namespace, counts: Counter) -> int:
    reader = csv.DictReader(source, skipinitialspace=True)
    fields = list(reader.fieldnames or [])
    if args.message_column not in fields:
        raise ValueError(
            f"input has no {args.message_column!r} column (columns: {', '.join(fields) or 'none'}); "
            "use --message-column"
        )
    has_source = args.source_column in fields
    out_fields = fields + [c for c in _output_columns(args) if c not in fields]
    writer = csv.DictWriter(sink, fieldnames=out_fields, lineterminator="\n")
    writer.writeheader()
    total = 0
    for rows in _chunks(reader, args.batch_size):
        messages = [(row.get(args.message_column) or "").strip() for row in rows]
        sources = [(row.get(args.source_column) or "").strip() or None for row in rows] if has_source else None
        for row, label in zip(rows, classifier.classify_batch(messages, sources)):
            row.update(_label_fields(label, args, counts))
            writer.writerow(row)
        total += len(rows)
    return total


def _run_jsonl(
    classifier: LogClassifier, source: TextIO, sink: TextIO, args: argparse.Namespace, counts: Counter
) -> int:
    def records() -> Iterator[Dict[str, Any]]:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number}: invalid JSON: {exc}") from None
            if not isinstance(record, dict) or not isinstance(record.get(args.message_column), str):
                raise ValueError(f"line {number}: expected an object with a string {args.message_column!r} key")
            yield record

    total = 0
    for batch in _chunks(records(), args.batch_size):
        messages = [r[args.message_column] for r in batch]
        sources = [_as_source(r.get(args.source_column)) for r in batch]
        for record, label in zip(batch, classifier.classify_batch(messages, sources)):
            record.update(_label_fields(label, args, counts))
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        total += len(batch)
    return total


def _run_text(
    classifier: LogClassifier, source: TextIO, sink: TextIO, args: argparse.Namespace, counts: Counter
) -> int:
    lines = (line.rstrip("\r\n") for line in source)
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow([args.message_column, *_output_columns(args)])
    total = 0
    for batch in _chunks((line for line in lines if line.strip()), args.batch_size):
        for message, label in zip(batch, classifier.classify_batch(batch)):
            fields = _label_fields(label, args, counts)
            writer.writerow([message, *(fields[c] for c in _output_columns(args))])
        total += len(batch)
    return total


# -- helpers ------------------------------------------------------------------


def _output_columns(args: argparse.Namespace) -> List[str]:
    columns = [args.label_column]
    if args.details:
        columns += [f"{args.label_column}_stage", f"{args.label_column}_confidence"]
    return columns


def _label_fields(label: Label, args: argparse.Namespace, counts: Counter) -> Dict[str, Any]:
    counts[label.stage or "unclassified"] += 1
    fields: Dict[str, Any] = {args.label_column: label.name}
    if args.details:
        fields[f"{args.label_column}_stage"] = label.stage or ""
        fields[f"{args.label_column}_confidence"] = "" if label.confidence is None else label.confidence
    return fields


def _as_source(value: Any) -> Optional[str]:
    return None if value is None or value == "" else str(value)


def _chunks(items: Any, size: int) -> Iterator[List[Any]]:
    batch: List[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _guess_format(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    return "text"


class _Stream:
    """A context manager that does not close standard streams."""

    def __init__(self, stream: TextIO, close: bool) -> None:
        self.stream, self.close = stream, close

    def __enter__(self) -> TextIO:
        return self.stream

    def __exit__(self, *exc: Tuple[Any, ...]) -> None:
        if self.close:
            self.stream.close()


def _open_in(path: str) -> _Stream:
    if path == "-":
        return _Stream(io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", newline=""), False)
    return _Stream(open(path, encoding="utf-8-sig", newline=""), True)


def _open_out(path: str) -> _Stream:
    if path == "-":
        return _Stream(sys.stdout, False)
    return _Stream(open(path, "w", encoding="utf-8", newline=""), True)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
