import csv
import io
import json

import pytest
import yaml

from logcascade import __version__
from logcascade.cli import main

CONFIG = {
    "stages": {
        "rules": {
            "type": "regex",
            "rules": [
                {"pattern": "logged in", "label": "User Action"},
                {"pattern": "^Backup", "label": "System"},
            ],
        },
        "legacy": {"type": "regex", "rules": [{"pattern": ".", "label": "Legacy"}]},
    },
    "pipeline": ["rules"],
    "routes": [{"source": "LegacyCRM", "pipeline": ["legacy"]}],
}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "logcascade.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    return str(path)


def read_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_classify_csv(tmp_path, config, capsys):
    src = tmp_path / "logs.csv"
    # same quirky formatting as the original sample: a space after the comma
    src.write_text(
        'source,log_message,id\nBilling, "User 1 logged in."\nLegacyCRM, "anything"\nX, "Backup done",7\nX, "???"\n'
    )
    assert main(["classify", str(src), "-c", config]) == 0
    out, err = capsys.readouterr()
    rows = read_csv(out)
    assert [r["label"] for r in rows] == ["User Action", "Legacy", "System", "Unclassified"]
    assert rows[2]["id"] == "7"
    assert "Classified 4 logs" in err and "rules 2" in err and "unclassified 1" in err


def test_classify_details_and_output_file(tmp_path, config, capsys):
    src = tmp_path / "logs.csv"
    src.write_text("msg\nBackup ok\nhuh\n")
    dst = tmp_path / "out.csv"
    code = main(
        [
            "classify",
            str(src),
            "-c",
            config,
            "-o",
            str(dst),
            "--message-column",
            "msg",
            "--label-column",
            "category",
            "--details",
            "--batch-size",
            "1",
            "-q",
        ]
    )
    assert code == 0 and capsys.readouterr().err == ""
    rows = read_csv(dst.read_text())
    assert rows[0] == {
        "msg": "Backup ok",
        "category": "System",
        "category_stage": "rules",
        "category_confidence": "1.0",
    }
    assert rows[1]["category_stage"] == "" and rows[1]["category"] == "Unclassified"


def test_classify_jsonl(tmp_path, config, capsys):
    src = tmp_path / "logs.jsonl"
    src.write_text(
        json.dumps({"log_message": "User 2 logged in", "n": 1})
        + "\n\n"
        + json.dumps({"log_message": "x", "source": "LegacyCRM"})
        + "\n"
    )
    assert main(["classify", str(src), "-c", config, "-q"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines == [
        {"log_message": "User 2 logged in", "n": 1, "label": "User Action"},
        {"log_message": "x", "source": "LegacyCRM", "label": "Legacy"},
    ]


def test_classify_text(tmp_path, config, capsys):
    src = tmp_path / "app.log"
    src.write_text("Backup started\n\nUser 3 logged in\n")
    assert main(["classify", str(src), "-c", config, "-q"]) == 0
    assert read_csv(capsys.readouterr().out) == [
        {"log_message": "Backup started", "label": "System"},
        {"log_message": "User 3 logged in", "label": "User Action"},
    ]


def test_input_errors(tmp_path, config, capsys):
    src = tmp_path / "logs.csv"
    src.write_text("text\nhello\n")
    assert main(["classify", str(src), "-c", config]) == 1
    assert "no 'log_message' column" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope\n")
    assert main(["classify", str(bad), "-c", config]) == 1
    assert "line 1: invalid JSON" in capsys.readouterr().err
    assert main(["classify", str(tmp_path / "missing.csv"), "-c", config]) == 1
    assert main(["classify", str(src), "-c", config, "--batch-size", "0"]) == 1


def test_config_error_exit_code(tmp_path, capsys):
    bad = tmp_path / "c.yaml"
    bad.write_text("stages: {}\n")
    assert main(["validate", str(bad)]) == 2
    assert "config error: stages: define at least one stage" in capsys.readouterr().err


def test_validate(config, capsys):
    assert main(["validate", config]) == 0
    out = capsys.readouterr().out
    assert "is valid" in out and "pipeline: rules" in out and "route LegacyCRM: legacy" in out


def test_init(tmp_path, capsys):
    path = tmp_path / "logcascade.yaml"
    assert main(["init", str(path)]) == 0
    assert main(["validate", str(path)]) == 0
    assert main(["init", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["init", str(path), "--force"]) == 0


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and __version__ in capsys.readouterr().out
