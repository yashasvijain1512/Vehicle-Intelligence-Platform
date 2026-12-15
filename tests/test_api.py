import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import models

from app.main import InferencePipeline, app, rule_based_intent


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    directory = tmp_path_factory.mktemp("weights")
    vehicle = models.mobilenet_v2(weights=None)
    vehicle.classifier[1] = torch.nn.Linear(vehicle.last_channel, 2)
    damage = models.resnet18(weights=None)
    damage.fc = torch.nn.Linear(damage.fc.in_features, 2)
    with torch.no_grad():
        vehicle.classifier[1].weight.zero_()
        vehicle.classifier[1].bias.copy_(torch.tensor([0.0, 1.0]))
        damage.fc.weight.zero_()
        damage.fc.bias.copy_(torch.tensor([1.0, 0.0]))
    torch.save({
        "model_arch": "mobilenet_v2",
        "classes": ["Bikes", "Cars"],
        "model_state_dict": vehicle.state_dict(),
    }, directory / "vehicle_type_classifier.pth")
    torch.save({
        "model_arch": "resnet18",
        "classes": ["Undamaged", "Damaged"],
        "model_state_dict": damage.state_dict(),
    }, directory / "car_damage_classifier.pth")
    return directory


@pytest.fixture(scope="module")
def client(checkpoints):
    torch.set_num_threads(1)
    from unittest.mock import patch

    with patch.dict("os.environ", {"WEIGHTS_DIR": str(checkpoints), "GOOGLE_API_KEY": ""}):
        with TestClient(app) as test_client:
            yield test_client


@pytest.fixture
def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_analyze_loads_models_and_returns_local_result(client, image_bytes):
    response = client.post(
        "/analyze",
        data={"customer_text": "How much is a quote?", "metadata_json": '{"year": 2023}'},
        files={"file": ("car.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.json() == {
        "vehicle_type": "Cars",
        "detected_damage": [],
        "customer_intent": "billing_quotation",
        "service_priority": "low",
    }


@pytest.mark.parametrize("metadata", ["not json", "[]", "null"])
def test_rejects_invalid_metadata(client, image_bytes, metadata):
    response = client.post(
        "/analyze",
        data={"customer_text": "help", "metadata_json": metadata},
        files={"file": ("car.png", image_bytes, "image/png")},
    )
    assert response.status_code == 422


def test_rejects_invalid_or_oversized_images(client):
    data = {"customer_text": "help", "metadata_json": "{}"}
    assert client.post("/analyze", data=data, files={"file": ("bad.png", b"bad")}).status_code == 422
    assert client.post(
        "/analyze", data=data, files={"file": ("large.png", b"x" * (10 * 1024 * 1024 + 1))}
    ).status_code == 413


def test_missing_checkpoints_fail_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        InferencePipeline(tmp_path, None)


def test_damage_prediction_takes_priority(client, image_bytes, monkeypatch):
    class DamagedModel:
        def __call__(self, tensor):
            return torch.tensor([[0.0, 1.0]])

    monkeypatch.setattr(app.state.pipeline, "damage_model", DamagedModel())
    response = client.post(
        "/analyze",
        data={"customer_text": "How much?", "metadata_json": "{}"},
        files={"file": ("car.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["detected_damage"] == ["visible damage detected"]
    assert response.json()["service_priority"] == "high"


def test_gemini_result_is_used(client, image_bytes, monkeypatch):
    class Models:
        def generate_content(self, **kwargs):
            class Response:
                text = json.dumps({
                    "vehicle_type": "Bikes",
                    "detected_damage": [],
                    "customer_intent": "general_inquiry",
                    "service_priority": "medium",
                })
            return Response()

    class Client:
        models = Models()

    monkeypatch.setattr(app.state.pipeline, "client", Client())
    response = client.post(
        "/analyze",
        data={"customer_text": "help", "metadata_json": "{}"},
        files={"file": ("car.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["vehicle_type"] == "Bikes"


def test_gemini_failure_falls_back_to_local_rules(client, image_bytes, caplog):
    class FailingModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("unavailable")

    class FailingClient:
        models = FailingModels()

    pipeline = app.state.pipeline
    pipeline.client = FailingClient()
    try:
        response = client.post(
            "/analyze",
            data={"customer_text": "accident", "metadata_json": json.dumps({})},
            files={"file": ("car.png", image_bytes, "image/png")},
        )
    finally:
        pipeline.client = None
    assert response.status_code == 200
    assert response.json()["customer_intent"] == "insurance_claim"
    assert response.json()["service_priority"] == "high"
    assert "Gemini reasoning failed" in caplog.text


def test_rule_precedence_matches_notebook():
    assert rule_based_intent("accident and urgent repair") == "insurance_claim"
