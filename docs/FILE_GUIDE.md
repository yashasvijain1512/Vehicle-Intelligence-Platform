# File guide

This guide covers the files in the initial baseline, including this guide.

| File | Purpose |
|---|---|
| `README.md` | Current capabilities, setup, API examples, limitations, and roadmap. |
| `.gitignore` | Keeps local environments, caches, secrets, and generated records out of Git. |
| `requirements.txt` | Runtime packages for the API, validation, multipart forms, and server. |
| `requirements-dev.txt` | Runtime packages plus packages used to run the API tests. |
| `app/__init__.py` | Marks the application as a Python package. |
| `app/main.py` | Defines the HTTP routes, validates submitted metadata and VIN format, and assembles records. |
| `app/schemas.py` | Defines validated request and response structures with Pydantic. |
| `app/intent.py` | Extracts a small, deterministic intent taxonomy and damage keywords; it is not an LLM. |
| `app/storage.py` | Stores and retrieves service records as local JSON files. |
| `tests/test_api.py` | Exercises intent, input validation, persistence, and honest reporting of unavailable vision. |
| `docs/FILE_GUIDE.md` | Explains the purpose of each tracked project file. |
| `docs/PROJECT_VISION.md` | Preserves the original README's planned architecture, features, and evaluation direction. |

Flow: a multipart analysis request is validated, simple text rules produce an
intent, supplied metadata is copied into a record, and the record is saved.
Uploaded images are discarded without analysis or storage. Every record is
flagged for human review; no vehicle or damage prediction is currently made.
