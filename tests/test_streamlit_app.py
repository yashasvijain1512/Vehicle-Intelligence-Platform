import io
import json

import torch
from PIL import Image
from streamlit.testing.v1 import AppTest
from torchvision import models

from app.main import VehicleServiceRecord


class UploadedImage:
    def __init__(self):
        image = io.BytesIO()
        Image.new("RGB", (16, 16)).save(image, format="PNG")
        self.data = image.getvalue()
        self.size = len(self.data)

    def getvalue(self):
        return self.data


def test_streamlit_requires_an_image(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    app = AppTest.from_file("streamlit_app.py").run()
    app.button[0].click().run()
    assert app.error[0].value == "Upload a vehicle image."
    assert not app.exception


def test_streamlit_rejects_non_object_metadata(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: UploadedImage())
    app = AppTest.from_file("streamlit_app.py").run()
    app.text_area[0].set_value("Need a quote")
    app.text_area[1].set_value("[]")
    app.button[0].click().run()
    assert app.error[0].value == "Vehicle metadata must be a JSON object."
    assert not app.exception


def test_streamlit_analyzes_with_local_pipeline(monkeypatch, tmp_path):
    class FakePipeline:
        def __init__(self, weights_dir, api_key):
            assert weights_dir == tmp_path
            assert api_key is None

        def analyze(self, image, text, metadata):
            assert image.mode == "RGB"
            assert text == "Need a quote"
            assert metadata == {"year": 2023}
            return VehicleServiceRecord(
                vehicle_type="Cars",
                detected_damage=[],
                customer_intent="billing_quotation",
                service_priority="low",
            )

    for name in ("vehicle_type_classifier.pth", "car_damage_classifier.pth"):
        (tmp_path / name).touch()
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: UploadedImage())
    monkeypatch.setattr("app.main.InferencePipeline", FakePipeline)
    app = AppTest.from_file("streamlit_app.py").run()
    app.text_area[0].set_value("Need a quote")
    app.text_area[1].set_value('{"year": 2023}')
    app.button[0].click().run()
    assert json.loads(app.json[0].value)["vehicle_type"] == "Cars"
    assert not app.exception


def test_streamlit_loads_real_checkpoints(monkeypatch, tmp_path):
    torch.set_num_threads(1)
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
    }, tmp_path / "vehicle_type_classifier.pth")
    torch.save({
        "model_arch": "resnet18",
        "classes": ["Undamaged", "Damaged"],
        "model_state_dict": damage.state_dict(),
    }, tmp_path / "car_damage_classifier.pth")
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: UploadedImage())
    app = AppTest.from_file("streamlit_app.py").run()
    app.text_area[0].set_value("Need a quote")
    app.button[0].click().run(timeout=30)
    assert json.loads(app.json[0].value) == {
        "vehicle_type": "Cars",
        "detected_damage": [],
        "customer_intent": "billing_quotation",
        "service_priority": "low",
    }
    assert not app.exception
