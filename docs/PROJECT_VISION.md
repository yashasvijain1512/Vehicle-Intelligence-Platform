# Project vision

The original README describes the following planned system. These are goals,
not descriptions of the current implementation.

## Inputs and outputs

Accept vehicle and damage images, customer text or chat logs, and vehicle
identifiers and metadata. Produce a validated, persisted service record through
a REST API, real-time WebSocket stream, and demo web UI.

## Planned components

- **Vehicle detection:** YOLOv8n exported to ONNX Runtime for car, motorcycle,
  bus, truck, and bicycle detection. Select a primary motor vehicle; estimate
  body style and retain ambiguous labels for metadata-assisted resolution.
- **Damage detection:** YOLOv8 fine-tuned on CarDD for dents, scratches, cracks,
  shattered glass, broken lamps, and flat tires. The proposed classical-CV
  fallback uses rust segmentation, scratch detection, and edge/orientation
  features for cracks or glass; mask people and send fallback results for
  human review. Estimate severity and image location.
- **Intent:** validated JSON from an OpenAI-compatible LLM with a deterministic
  fallback and extraction of VINs, registration numbers, odometer, budget,
  and dates. Generate technician notes from the fused record with a template
  fallback.
- **Metadata:** combine request fields, a local registry dataset, NHTSA vPIC,
  and offline VIN decoding, including manufacturer, year, and check digit.
- **Fusion:** compare vehicle image and registry class, compare stated and
  visible damage, flag missing insurance evidence, add maintenance based on
  mileage, estimate service items and costs, and record priority and reasons
  for human review.
- **Streaming:** concurrent processing branches and latest-frame-wins
  back-pressure; finalization creates a record from the best frame and context.
- **Deployment:** container deployment and options for Hugging Face Spaces,
  Render, or a local tunnel. Production requires secure data handling and
  durable multi-instance storage.

## Intended evaluation

Train a damage detector using appropriately licensed and labeled data, and
evaluate it on a separate held-out set. Evaluate vehicle-type accuracy and
inference latency on labeled images. The original README proposed CarDD or a
YOLO-format damage dataset and a Colab T4 GPU, but supplied no data, trained
weights, target thresholds, measured results, or reproducible benchmarks.
Define these with the project owner before claiming model performance.

Proposed future paths included `app/cv/`, `app/nlp/`, `app/metadata/`,
`app/reasoning/`, `app/records/`, `training/`, `models/`, and deployment files;
they do not yet exist.
