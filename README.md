# Vehicle Intelligence Platform

A multi-modal vehicle service analysis system built in Google Colab. The notebook combines computer-vision classification, customer-intent parsing, structured vehicle metadata, Gemini 2.5 Flash reasoning, and a FastAPI endpoint for real-time structured inference.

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
    T[Customer text] --> G[Gemini 2.5 Flash<br/>or rule-based fallback]
    M[Vehicle metadata JSON] --> R[Multi-modal reasoning]
    V --> R
    D --> R
    G --> R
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

When `GOOGLE_API_KEY` is unavailable or Gemini fails, the pipeline uses deterministic keyword rules instead.

### Multi-modal reasoning

The final pipeline sends the CV vehicle type, CV damage status, customer text, and vehicle metadata to Gemini 2.5 Flash for contextual fusion.

The resulting response is constrained to the following Pydantic schema:

```python
class VehicleServiceRecord(BaseModel):
    vehicle_type: str
    detected_damage: list[str]
    customer_intent: str
    service_priority: str  # high, medium, or low
```

The fallback reasoner:

- Returns the predicted vehicle type and damage status from the local CV models.
- Parses intent with Gemini or the rule-based parser.
- Assigns `high` priority to damage, urgent repairs, and insurance claims.
- Assigns `low` priority to billing quotations.
- Otherwise assigns `medium` priority.

## FastAPI endpoint

The notebook starts FastAPI inside Colab on port `8001` using `uvicorn` and `nest_asyncio`.

| Method | Endpoint | Input | Output |
|---|---|---|---|
| `POST` | `/analyze` | Multipart image plus `customer_text` and `metadata_json` form fields | `VehicleServiceRecord` JSON |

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
    "scratches and minor dents detected"
  ],
  "customer_intent": "insurance_claim",
  "service_priority": "high"
}
```

FastAPI also provides interactive API documentation at `/docs` while the Colab server is running.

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

The notebook installs and uses:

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

The notebook includes end-to-end tests that send generated or uploaded images to the FastAPI `/analyze` endpoint and verify a structured HTTP 200 JSON response.

It also demonstrates both localhost requests on port `8001` and public Localtunnel requests.

## Current limitations

- Datasets and trained weights are loaded from Google Drive, so the notebook is not a standalone repository-only deployment.
- Damage and vehicle classifiers depend on the notebook dataset paths and Colab runtime setup.
- The TWCS intent labels are generated from keyword rules rather than original vehicle-specific annotations.
- Gemini requires `GOOGLE_API_KEY`; missing credentials trigger local fallbacks.
- The notebook currently exposes damage as a binary status rather than localized damage regions or damage types.
- Colab and Localtunnel are development environments, not production hosting.
