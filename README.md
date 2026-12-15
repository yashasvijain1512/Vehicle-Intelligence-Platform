# Vehicle Intelligence Platform

An early baseline for a multimodal vehicle-service assistant. The current
implementation creates a structured service record from a customer message
and supplied vehicle details. **It does not yet analyze images, train models,
decode VINs, use an LLM, provide WebSockets, or offer a production deployment.**
Uploaded images are discarded without being analyzed or stored, and every
record requires human review.

## Run locally

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the interactive API. To run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Report the implemented capabilities. |
| POST | `/api/v1/intent` | Extract rule-based intent from `{"text": "..."}`. |
| POST | `/api/v1/analyze` | Create a record from multipart form fields `message`, optional `vin`, `registration_number`, `metadata` (JSON object), and `image`. |
| GET | `/api/v1/records` | List locally stored records. |
| GET | `/api/v1/records/{id}` | Retrieve a record by UUID. |

For example:

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F 'message=Please check the scratch on my car' \
  -F 'vin=1HGCM82633A004352' \
  -F 'metadata={"make":"Honda"}'
```

VIN validation checks format only, not the check digit or ownership. Metadata
is unverified user input. Intent extraction is keyword-based and can be
wrong; it does not understand negation or reliably identify urgency. No
diagnosis, repair recommendation, cost estimate, or safety decision should
be based on this baseline.

Records containing customer messages and vehicle information are saved as
JSON in `data/records/`, or in the directory set by `VIP_RECORDS_DIR`. This
prototype has no authentication, authorization, encryption, retention policy,
or upload-size controls. Use only non-sensitive test data on a trusted local
machine; do not expose it publicly or use it for real customers.

## Planned direction

1. Establish labeled datasets, licensing, train/validation/test splits, and
   measurable accuracy and latency targets before training.
2. Train and evaluate vehicle/damage models on held-out data, then integrate
   inference with explicit confidence and human-review behavior.
3. Add richer intent/metadata handling and multimodal consistency checks.
4. Add bounded real-time streaming, a demo UI, production security and
   persistence, and deployment configuration.

No model metrics or performance targets have been verified yet. See
[`docs/PROJECT_VISION.md`](docs/PROJECT_VISION.md) for the original planned
architecture and [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) for an explanation
of every file.
