import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from google import genai
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from torchvision import models, transforms

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class VehicleServiceRecord(BaseModel):
    vehicle_type: str
    detected_damage: list[str]
    customer_intent: str
    service_priority: Literal["high", "medium", "low"]


def rule_based_intent(text: str) -> str:
    text = text.lower()
    rules = (
        ("insurance_claim", ("insurance", "accident", "claim", "collision", "dent", "scratch")),
        ("regular_maintenance", ("service", "oil", "tire", "maintenance", "wash", "checkup", "tune")),
        ("urgent_repair", ("broken", "repair", "emergency", "engine", "flat", "failed", "smoke", "heat", "urgent")),
        ("billing_quotation", ("price", "cost", "charge", "bill", "quote", "pay", "fee", "how much")),
    )
    return next((intent for intent, keywords in rules if any(k in text for k in keywords)), "general_inquiry")


def load_checkpoint(path: Path, architecture: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_arch") != architecture:
        raise ValueError(f"{path}: expected {architecture} checkpoint")
    classes = checkpoint.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes):
        raise ValueError(f"{path}: checkpoint must contain a non-empty list of class names")
    if len(set(classes)) != len(classes):
        raise ValueError(f"{path}: class names must be unique")
    if architecture == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = torch.nn.Linear(model.last_channel, len(classes))
    else:
        if set(classes) != {"Undamaged", "Damaged"}:
            raise ValueError(f"{path}: damage classes must be Undamaged and Damaged")
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), classes


class InferencePipeline:
    def __init__(self, weights_dir: Path, api_key: str | None):
        self.vehicle_model, self.vehicle_classes = load_checkpoint(
            weights_dir / "vehicle_type_classifier.pth", "mobilenet_v2"
        )
        self.damage_model, self.damage_classes = load_checkpoint(
            weights_dir / "car_damage_classifier.pth", "resnet18"
        )
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.client = genai.Client(api_key=api_key) if api_key else None

    def analyze(self, image: Image.Image, text: str, metadata: dict) -> VehicleServiceRecord:
        tensor = self.transform(image).unsqueeze(0)
        with torch.inference_mode():
            vehicle = self.vehicle_classes[self.vehicle_model(tensor).argmax(dim=1).item()]
            damage = self.damage_classes[self.damage_model(tensor).argmax(dim=1).item()] == "Damaged"

        if self.client:
            prompt = (
                "Synthesize these observations and the image into a vehicle service record.\n"
                f"CV vehicle type: {vehicle}\n"
                f"CV damage status: {'Visible damage detected' if damage else 'No obvious visible damage'}\n"
                f"Customer request: {text}\nVehicle metadata: {json.dumps(metadata)}"
            )
            try:
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[image, prompt],
                    config={"response_mime_type": "application/json", "response_schema": VehicleServiceRecord},
                )
                return VehicleServiceRecord.model_validate_json(response.text)
            except Exception:
                logger.warning("Gemini reasoning failed; using local rules", exc_info=True)

        intent = rule_based_intent(text)
        priority = "high" if damage or intent in ("urgent_repair", "insurance_claim") else (
            "low" if intent == "billing_quotation" else "medium"
        )
        return VehicleServiceRecord(
            vehicle_type=vehicle,
            detected_damage=["visible damage detected"] if damage else [],
            customer_intent=intent,
            service_priority=priority,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    weights_dir = Path(os.environ.get("WEIGHTS_DIR", "weights"))
    app.state.pipeline = await run_in_threadpool(
        InferencePipeline, weights_dir, os.environ.get("GOOGLE_API_KEY")
    )
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/analyze", response_model=VehicleServiceRecord)
async def analyze_vehicle(
    request: Request,
    customer_text: str = Form(...),
    metadata_json: str = Form(...),
    file: UploadFile = File(...),
):
    try:
        metadata = json.loads(metadata_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="metadata_json must be valid JSON") from exc
    if not isinstance(metadata, dict):
        raise HTTPException(status_code=422, detail="metadata_json must be a JSON object")

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB limit")
    try:
        with Image.open(io.BytesIO(contents)) as uploaded:
            image = uploaded.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail="file must be a valid image") from exc
    return await run_in_threadpool(request.app.state.pipeline.analyze, image, customer_text, metadata)
