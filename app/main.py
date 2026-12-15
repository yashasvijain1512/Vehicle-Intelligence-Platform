import json
import re
from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from app.intent import extract_intent
from app.schemas import Intent, IntentRequest, ServiceRecord, VehicleMetadata
from app.storage import get_record, list_records, save_record

app = FastAPI(title="Vehicle Intelligence Platform", version="0.1.0")

_VIN = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")


def normalize_vin(vin: str | None) -> str | None:
    if vin is None or not vin.strip():
        return None
    normalized = vin.strip().upper()
    if not _VIN.fullmatch(normalized):
        raise HTTPException(status_code=422, detail="VIN must contain 17 letters or digits, excluding I, O and Q")
    return normalized


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "vision": "not_available",
        "intent": "rule_based",
        "metadata": "request_only",
    }


@app.post("/api/v1/intent", response_model=Intent)
def intent(request: IntentRequest) -> Intent:
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be blank")
    return extract_intent(request.text)


@app.post("/api/v1/analyze", response_model=ServiceRecord, status_code=201)
async def analyze(
    message: Annotated[str, Form(min_length=1, max_length=10000)],
    vin: Annotated[str | None, Form()] = None,
    registration_number: Annotated[str | None, Form(max_length=64)] = None,
    metadata: Annotated[str | None, Form(max_length=10000)] = None,
    image: Annotated[UploadFile | None, File()] = None,
) -> ServiceRecord:
    if not message.strip():
        raise HTTPException(status_code=422, detail="Message must not be blank")
    supplied = {}
    if metadata:
        try:
            supplied = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="Metadata must be a JSON object") from exc
        if not isinstance(supplied, dict):
            raise HTTPException(status_code=422, detail="Metadata must be a JSON object")
    vehicle = VehicleMetadata(
        vin=normalize_vin(vin),
        registration_number=registration_number.strip() if registration_number else None,
        supplied=supplied,
    )
    record = ServiceRecord(
        id=uuid4(),
        created_at=datetime.now(timezone.utc),
        message=message,
        intent=extract_intent(message),
        vehicle=vehicle,
        image_supplied=image is not None,
        vision_status="not_available",
        review_reasons=[
            "Vision analysis is not available; inspect the vehicle and verify all findings.",
            "Intent and supplied vehicle information have not been independently verified.",
        ],
    )
    if image is not None:
        await image.close()
    save_record(record)
    return record


@app.get("/api/v1/records", response_model=list[ServiceRecord])
def records() -> list[ServiceRecord]:
    return list_records()


@app.get("/api/v1/records/{record_id}", response_model=ServiceRecord)
def record_by_id(record_id: UUID) -> ServiceRecord:
    record = get_record(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return record
