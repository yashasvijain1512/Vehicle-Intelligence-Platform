from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VIP_RECORDS_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_rule_based_intent(client):
    assert client.get("/health").json()["vision"] == "not_available"
    response = client.post("/api/v1/intent", json={"text": "Urgent: scratches and a dent"})
    assert response.status_code == 200
    assert response.json() == {
        "category": "damage",
        "urgency": "urgent",
        "mentioned_damage": ["scratch", "dent"],
    }
    assert client.post("/api/v1/intent", json={"text": "   "}).status_code == 422


def test_analyze_persists_unverified_record(client):
    response = client.post(
        "/api/v1/analyze",
        data={
            "message": "Please service my vehicle",
            "vin": "1hgcm82633a004352",
            "metadata": '{"make":"Honda"}',
        },
        files={"image": ("vehicle.jpg", b"sample", "image/jpeg")},
    )
    assert response.status_code == 201
    record = response.json()
    assert record["vehicle"]["vin"] == "1HGCM82633A004352"
    assert record["vehicle"]["supplied"] == {"make": "Honda"}
    assert record["intent"]["category"] == "maintenance"
    assert record["image_supplied"] is True
    assert record["vision_status"] == "not_available"
    assert record["requires_human_review"] is True
    assert client.get(f"/api/v1/records/{record['id']}").json() == record
    assert client.get("/api/v1/records").json() == [record]


@pytest.mark.parametrize(
    "data",
    [
        {"message": "   "},
        {"message": "Check", "vin": "invalid"},
        {"message": "Check", "metadata": "not json"},
        {"message": "Check", "metadata": "[]"},
    ],
)
def test_invalid_requests_are_rejected_without_records(client, data):
    assert client.post("/api/v1/analyze", data=data).status_code == 422
    assert client.get("/api/v1/records").json() == []


def test_missing_record(client):
    assert client.get(f"/api/v1/records/{uuid4()}").status_code == 404
    assert client.get("/api/v1/records/not-a-uuid").status_code == 422
