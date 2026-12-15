# Vehicle Intelligence Platform

A multi-modal vehicle service analysis system with a Streamlit app, a standalone FastAPI service, and a Google Colab training notebook. Both interfaces combine computer-vision classification, customer request text, structured vehicle metadata, and optional Gemini 2.5 Flash reasoning.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yashasvijain1512/Vehicle-Intelligence-Platform/blob/main/Vehicle_intelligence_system.ipynb)

The system accepts a vehicle image, customer request text, and JSON vehicle metadata, then returns:

- Predicted vehicle type
- Detected exterior damage status
- Customer intent
- Suggested service priority

## Project notebook

Open [`Vehicle_intelligence_system.ipynb`](Vehicle_intelligence_system.ipynb) in Google Colab. It is organized as an end-to-end workflow:

1. Install dependencies and configure Colab secrets.
2. Train and cross-validate a vehicle-type classifier.
3. Train and cross-validate a car-damage classifier.
4. Train a customer-intent classifier from the TWCS dataset.
5. Integrate the trained models with FastAPI.
6. Add Gemini 2.5 Flash semantic reasoning.
7. Save and reload model weights.
8. Start a local Colab API and expose it with Localtunnel.
9. Verify the API with real-time test requests.

## System pipeline

```mermaid
flowchart LR
    I[Vehicle image] --> V[MobileNetV2<br/>vehicle type]
    I --> D[ResNet18<br/>damage status]
    T[Customer text] --> R[Gemini 2.5 Flash<br/>or rule-based fallback]
    M[Vehicle metadata JSON] --> R
    I --> R
    V --> R
    D --> R
    R --> S[Pydantic VehicleServiceRecord]
    S --> API[FastAPI POST /analyze]
```

### Vehicle type classification

- Architecture: pre-trained **MobileNetV2**
- Training: 3-fold stratified cross-validation
- Dataset: 5,588 images across 7 Google Drive folders
- Classes:
  - Auto Rickshaws
  - Bikes
  - Cars
  - Motorcycles
  - Planes
  - Ships
  - Trains

**Cross-validation result:** 96.00% accuracy, 96.07% weighted precision, 96.00% weighted recall, and 95.99% weighted F1-score.

### Car damage classification

- Architecture: fine-tuned **ResNet18**
- Binary classes: `Undamaged` and `Damaged`
- Validation: annotation parsing with VIA metadata and cross-validation
- Dataset size reported by the notebook: 168 images

**Cross-validation result:** 99.40% accuracy, 98.82% damage precision, 100% damage recall, and 99.41% damage F1-score.

> These values come from the notebook run. The final deployed damage status should not be treated as production-certified without independent validation and a balanced, external test dataset.

### Customer intent parsing

The notebook includes two intent mechanisms:

1. A **TF-IDF + Logistic Regression** classifier trained on filtered TWCS customer tweets.
2. A **Gemini 2.5 Flash** parser with strict Pydantic JSON output.

Intent classes:

- `insurance_claim`
- `regular_maintenance`
- `urgent_repair`
- `billing_quotation`
- `general_inquiry`

The notebook derives training labels with keyword-based rules, filters 25,000 TWCS rows to 6,323 incoming customer requests, and uses 3-fold stratified cross-validation.

**Cross-validation result:** 92.72% accuracy, 92.51% weighted precision, 92.72% weighted recall, and 92.53% weighted F1-score.

The standalone API does not load the notebook's TF-IDF classifier. When
`GOOGLE_API_KEY` is unavailable or Gemini fails, it uses deterministic keyword
rules instead.

### Multi-modal reasoning

When enabled, the standalone service sends the image, CV vehicle type, CV damage
status, customer text, and vehicle metadata to Gemini 2.5 Flash for contextual
fusion.

The resulting response is constrained to the following Pydantic schema:

```python
from typing import Literal
from pydantic import BaseModel

class VehicleServiceRecord(BaseModel):
    vehicle_type: str
    detected_damage: list[str]
    customer_intent: str
    service_priority: Literal["high", "medium", "low"]
```

The fallback reasoner:

- Returns the predicted vehicle type and damage status from the local CV models.
- Parses intent with the rule-based parser.
- Assigns `high` priority to damage, urgent repairs, and insurance claims.
- Assigns `low` priority to billing quotations.
- Otherwise assigns `medium` priority.

## Model checkpoints

The Streamlit app and standalone API run independently of Colab, but require
two trained model checkpoints that are not included in the repository. Re-run
the training and save cells in the updated notebook, then copy
`vehicle_type_classifier.pth` and `car_damage_classifier.pth` from its Drive
`weights` directory into a local `weights/` directory. Earlier notebook exports
were initialized models rather than trained models; do not use those exports.
The notebook exports the final cross-validation fold, not a model retrained on
the full dataset. Only load checkpoint files from a trusted source.

Create the following directory with the regenerated files:

```text
weights/
├── vehicle_type_classifier.pth
└── car_damage_classifier.pth
```

## Streamlit app

The Streamlit app loads the checkpoints directly and does not require the
FastAPI server. From the repository root, using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the displayed URL, upload a vehicle image, enter the customer request and a
JSON object for metadata, then select **Analyze**. Images are limited to
10 MiB. Set `WEIGHTS_DIR` if the checkpoint directory is not `weights/`.
Optionally set `GOOGLE_API_KEY` to enable Gemini; the image, request, and
metadata will then be sent to Google. Without the key or if Gemini fails, the
app uses the local image models and keyword-based rules.

### Streamlit Community Cloud

1. Put the updated app files and both trained checkpoints in the GitHub branch
   you will deploy. The default paths are `weights/vehicle_type_classifier.pth`
   and `weights/car_damage_classifier.pth`. These files are intentionally
   ignored by Git; add them explicitly if you choose to store them in the
   repository. Git LFS can be used for large files.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   using that repository and branch, with `streamlit_app.py` as the entry point.
   Select Python 3.11 in advanced settings.
3. Optionally add a root-level `GOOGLE_API_KEY = "your-key"` to the app's Secrets settings.
   Set `WEIGHTS_DIR` there only if the checkpoints are at a different path in the
   deployed filesystem.

Only publish model files you are authorized to share. Checkpoints committed to a
public repository are public; do not commit API keys or `.streamlit/secrets.toml`.
The app cannot analyze images until both compatible checkpoint files are
available. It does not provide authentication; restrict access appropriately
before using sensitive data.

## Standalone FastAPI deployment

### Docker

Build and run the CPU image from the repository root:

```bash
docker build -t vehicle-intelligence .
docker run --rm -p 8001:8001 \
  -v "$(pwd)/weights:/app/weights:ro" \
  vehicle-intelligence
```

To enable Gemini, set `GOOGLE_API_KEY` in your shell and add
`-e GOOGLE_API_KEY` to the `docker run` command. Do not put the key in the image.

### Local Python

From the repository root, create a Python 3.11 virtual environment and start
the service:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### Configuration

| Environment variable | Default | Description |
|---|---|---|
| `WEIGHTS_DIR` | `weights` | Directory containing both checkpoint files. For Docker, mount it into the container and set this to the container path if different from `/app/weights`. |
| `GOOGLE_API_KEY` | Unset | Enables Gemini reasoning. The image, customer text, and metadata are sent to Google. Without a key, or if Gemini fails, the service uses the local image models and keyword rules. |

Both deployment methods run inference on CPU. Startup fails if checkpoints are
missing or incompatible.

The service does not provide authentication or TLS; put it behind an appropriate
gateway before exposing it publicly. Predictions are experimental and should not
be treated as production-certified.

## FastAPI endpoint

The standalone service and the notebook both expose the endpoint on port `8001`.

| Method | Endpoint | Input | Output |
|---|---|---|---|
| `POST` | `/analyze` | Multipart image plus `customer_text` and `metadata_json` form fields | `VehicleServiceRecord` JSON |

For the standalone service, all three multipart fields are required. `file`
must be a valid image no larger than 10 MiB; `metadata_json` must be a JSON
object encoded as a string.

Example request with `curl`:

```bash
curl -X POST "http://127.0.0.1:8001/analyze" \
  -F "file=@vehicle.jpg" \
  -F "customer_text=I had an accident and need insurance claim assistance." \
  -F 'metadata_json={"year":2023,"vehicle_model":"Honda Civic","fuel_type":"Petrol"}'
```

Example response:

```json
{
  "vehicle_type": "Cars",
  "detected_damage": [
    "visible damage detected"
  ],
  "customer_intent": "insurance_claim",
  "service_priority": "high"
}
```

The example shows the local fallback; Gemini responses may differ. The local
damage model reports only binary damage status, not damage type or location.
Invalid images, missing fields, or invalid/non-object metadata return HTTP
`422`; images over 10 MiB return `413`. Interactive API documentation is
available at `http://127.0.0.1:8001/docs` while the server is running.

## Run the notebook

1. Open the notebook in Google Colab.
2. Mount Google Drive when prompted.
3. Place the datasets at:

```text
/content/drive/MyDrive/Colab Notebooks/Vehicle Intelligence datasets/Vehicles
/content/drive/MyDrive/Colab Notebooks/Vehicle Intelligence datasets/archive
/content/drive/MyDrive/Colab Notebooks/Vehicle Intelligence datasets/twcs/twcs.csv
```

4. Add a Gemini API key as the Colab secret `GOOGLE_API_KEY` for LLM reasoning.
5. Run the notebook cells from top to bottom.
6. Use the generated Localtunnel URL for an external real-time request.

The notebook saves trained checkpoints to Google Drive:

- `weights/vehicle_type_classifier.pth`
- `weights/car_damage_classifier.pth`

Both checkpoints use PyTorch and are reloaded for device-aware CPU or CUDA inference.

## Dependencies

The Streamlit and standalone API dependencies are pinned in `requirements.txt`; test
dependencies are listed in `requirements-dev.txt`. The notebook also uses:

- Google GenAI SDK
- PyTorch and torchvision
- Pillow
- Pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Pydantic
- FastAPI
- Uvicorn
- `nest-asyncio`
- Localtunnel

## Verification

To run the standalone API tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests create synthetic checkpoints; they do not measure model accuracy.

The notebook includes end-to-end tests that send generated or uploaded images to the FastAPI `/analyze` endpoint and verify a structured HTTP 200 JSON response.

It also demonstrates both localhost requests on port `8001` and public Localtunnel requests.

## Current limitations

- The notebook datasets and trained weights are stored on Google Drive; standalone deployment requires separately supplied checkpoints.
- Training the damage and vehicle classifiers depends on the notebook dataset paths and Colab runtime setup.
- The TWCS intent labels are generated from keyword rules rather than original vehicle-specific annotations.
- Gemini requires `GOOGLE_API_KEY`; missing credentials trigger local fallbacks.
- The local damage classifier exposes binary status rather than localized damage regions or damage types.
- Colab and Localtunnel are development environments, not production hosting.
