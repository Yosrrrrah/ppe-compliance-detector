from types import SimpleNamespace

import pytest

pytest.importorskip("ultralytics")

from src.models import architecture  # noqa: E402


def test_build_model_uses_ultralytics_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    model = object()
    monkeypatch.setattr(architecture, "YOLO", lambda name: (name, model))

    assert architecture.build_model("yolo11s.pt") == ("yolo11s.pt", model)


def test_describe_model_returns_name_size_flops_and_class_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTorchModel:
        yaml = {"yaml_file": "yolo11s.yaml", "nc": 12}

        def parameters(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(numel=lambda: 3), SimpleNamespace(numel=lambda: 11)]

    fake_model = SimpleNamespace(
        model=FakeTorchModel(),
        ckpt_path="yolo11s.pt",
        names={index: f"class_{index}" for index in range(12)},
    )
    monkeypatch.setattr(architecture, "get_flops", lambda model, imgsz: 8.2)

    assert architecture.describe_model(fake_model) == {
        "name": "yolo11s",
        "parameters": 14,
        "gflops": 8.2,
        "classes": 12,
    }
