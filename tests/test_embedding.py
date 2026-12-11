import pytest

from logcascade import ConfigError, EmbeddingStage, MissingDependencyError

sklearn = pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")
from sklearn.linear_model import LogisticRegression  # noqa: E402


@pytest.fixture
def model():
    X = [[3, 0], [2, 0], [4, 0], [0, 3], [0, 2], [0, 4]]
    y = ["Error", "Error", "Error", "Security", "Security", "Security"]
    return LogisticRegression().fit(X, y)


def test_labels_with_confidence(model, fake_encoder):
    stage = EmbeddingStage(model, encoder=fake_encoder, threshold=0.6)
    stage.name = "embedding"
    label = stage.classify("error error error")
    assert label.name == "Error" and label.stage == "embedding" and label.confidence > 0.6
    assert stage.classify("login login login").name == "Security"


def test_low_confidence_passes_on(model, fake_encoder):
    stage = EmbeddingStage(model, encoder=fake_encoder, threshold=0.6)
    assert stage.classify("error login") is None  # ambiguous: ~50/50


def test_batch_encodes_once(model, fake_encoder):
    stage = EmbeddingStage(model, encoder=fake_encoder)
    labels = stage.classify_batch(["error error", "login login", "error"])
    assert [label.name for label in labels] == ["Error", "Security", "Error"]
    assert len(fake_encoder.calls) == 1
    assert stage.classify_batch([]) == []


def test_loads_classifier_from_file_lazily(model, fake_encoder, tmp_path):
    path = tmp_path / "clf.joblib"
    joblib.dump(model, path)
    stage = EmbeddingStage(path, encoder=fake_encoder)
    assert stage._classifier is None
    assert stage.classify("error error").name == "Error"


def test_bad_files(tmp_path, fake_encoder):
    with pytest.raises(ConfigError, match="not found"):
        EmbeddingStage(tmp_path / "missing.joblib", encoder=fake_encoder).classify("x")
    path = tmp_path / "not_a_model.joblib"
    joblib.dump({"hello": 1}, path)
    with pytest.raises(ConfigError, match="fitted classifier"):
        EmbeddingStage(path, encoder=fake_encoder).classify("x")


def test_threshold_range(model):
    with pytest.raises(ConfigError, match="between 0 and 1"):
        EmbeddingStage(model, threshold=1.5)


def test_missing_sentence_transformers(model, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(MissingDependencyError, match=r"logcascade\[embedding\]"):
        EmbeddingStage(model).classify("x")
