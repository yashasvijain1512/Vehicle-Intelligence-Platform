import io
import json
import logging
import os
import pickle
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.main import InferencePipeline, MAX_IMAGE_BYTES

logger = logging.getLogger(__name__)
CHECKPOINTS = ("vehicle_type_classifier.pth", "car_damage_classifier.pth")


@st.cache_resource
def load_pipeline(weights_dir: str, api_key: str | None, checkpoint_versions: tuple):
    return InferencePipeline(Path(weights_dir), api_key)


st.set_page_config(page_title="Vehicle Intelligence")
st.title("Vehicle Intelligence")
st.write("Analyze a vehicle image, customer request, and vehicle metadata.")

api_key = os.environ.get("GOOGLE_API_KEY")
if api_key:
    st.info("Gemini is enabled. The image, request, and metadata will be sent to Google.")
else:
    st.info("Gemini is disabled. Local models and keyword-based rules will be used.")

with st.form("analysis"):
    uploaded_file = st.file_uploader("Vehicle image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    customer_text = st.text_area("Customer request")
    metadata_text = st.text_area("Vehicle metadata (JSON object)", value="{}")
    submitted = st.form_submit_button("Analyze")

if submitted:
    if uploaded_file is None:
        st.error("Upload a vehicle image.")
        st.stop()
    if uploaded_file.size > MAX_IMAGE_BYTES:
        st.error("The image must be no larger than 10 MiB.")
        st.stop()
    if not customer_text.strip():
        st.error("Enter a customer request.")
        st.stop()
    try:
        metadata = json.loads(metadata_text)
    except json.JSONDecodeError:
        st.error("Vehicle metadata must be valid JSON.")
        st.stop()
    if not isinstance(metadata, dict):
        st.error("Vehicle metadata must be a JSON object.")
        st.stop()

    try:
        with Image.open(io.BytesIO(uploaded_file.getvalue())) as uploaded_image:
            image = uploaded_image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Upload a valid image.")
        st.stop()

    weights_dir = Path(os.environ.get("WEIGHTS_DIR", "weights")).resolve()
    try:
        checkpoint_versions = tuple(
            (path.stat().st_mtime_ns, path.stat().st_size)
            for path in (weights_dir / name for name in CHECKPOINTS)
        )
        with st.spinner("Loading models and analyzing the image..."):
            pipeline = load_pipeline(str(weights_dir), api_key, checkpoint_versions)
            result = pipeline.analyze(image, customer_text, metadata)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError):
        logger.exception("Could not load models or analyze the request")
        st.error("Analysis failed. Check the server logs and verify that both compatible checkpoints are available.")
        st.stop()

    st.subheader("Analysis")
    st.json(result.model_dump())
