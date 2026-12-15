import os
from pathlib import Path
from uuid import UUID

from app.schemas import ServiceRecord


def records_dir() -> Path:
    return Path(os.environ.get("VIP_RECORDS_DIR", "data/records"))


def save_record(record: ServiceRecord) -> None:
    directory = records_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{record.id}.json").write_text(
        record.model_dump_json(indent=2), encoding="utf-8"
    )


def get_record(record_id: UUID) -> ServiceRecord | None:
    path = records_dir() / f"{record_id}.json"
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return ServiceRecord.model_validate_json(content)


def list_records() -> list[ServiceRecord]:
    directory = records_dir()
    if not directory.exists():
        return []
    return [
        ServiceRecord.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]
