from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Intent(BaseModel):
    category: Literal["damage", "maintenance", "inspection", "general"]
    urgency: Literal["normal", "urgent"]
    mentioned_damage: list[str] = Field(default_factory=list)


class IntentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


class VehicleMetadata(BaseModel):
    vin: str | None = None
    registration_number: str | None = None
    supplied: dict = Field(default_factory=dict)


class ServiceRecord(BaseModel):
    id: UUID
    created_at: datetime
    message: str
    intent: Intent
    vehicle: VehicleMetadata
    image_supplied: bool
    vision_status: Literal["not_available"]
    requires_human_review: bool = True
    review_reasons: list[str]
