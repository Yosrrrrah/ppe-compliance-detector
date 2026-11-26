from pathlib import Path
import pytest

from scripts import atomic_directory


def _write_generation(directory: Path, value: str) -> None:
    directory.mkdir()
    (directory / "model.onnx").write_text(value, encoding="utf-8")
    (directory / "metadata.json").write_text(value, encoding="utf-8")


def test_exchange_promotes_complete_staging_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production = tmp_path / "production"
    staging = tmp_path / "production_staging"
    _write_generation(production, "old")
    _write_generation(staging, "new")

    def exchange(first: Path, second: Path) -> bool:
        temporary = tmp_path / "exchange-temp"
        temporary.mkdir()
        (temporary / "old").write_bytes((second / "model.onnx").read_bytes())
        (temporary / "old-metadata").write_bytes((second / "metadata.json").read_bytes())
        for path in second.iterdir():
            path.unlink()
        second.rmdir()
        second.mkdir()
        for path in first.iterdir():
            path.replace(second / path.name)
        first.rmdir()
        first.mkdir()
        (first / "model.onnx").write_bytes((temporary / "old").read_bytes())
        (first / "metadata.json").write_bytes((temporary / "old-metadata").read_bytes())
        (temporary / "old").unlink()
        (temporary / "old-metadata").unlink()
        temporary.rmdir()
        return True

    monkeypatch.setattr(atomic_directory, "_rename_exchange", exchange)

    atomic_directory.exchange_directories(staging, production)

    assert not staging.exists()
    assert (production / "model.onnx").read_text(encoding="utf-8") == "new"
    assert (production / "metadata.json").read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob(".production.backup-*"))


def test_unsupported_platform_leaves_both_generations_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    production = tmp_path / "production"
    staging = tmp_path / "production_staging"
    _write_generation(production, "old")
    _write_generation(staging, "new")
    monkeypatch.setattr(atomic_directory, "_rename_exchange", lambda *_: False)
    monkeypatch.setattr(atomic_directory, "_rename_exchange", lambda *_: False)

    with pytest.raises(OSError, match="does not support atomic exchange"):
        atomic_directory.exchange_directories(staging, production)

    assert (production / "model.onnx").read_text(encoding="utf-8") == "old"
    assert (production / "metadata.json").read_text(encoding="utf-8") == "old"
    assert (staging / "model.onnx").read_text(encoding="utf-8") == "new"
