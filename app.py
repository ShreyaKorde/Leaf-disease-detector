"""Streamlit app: upload or capture a leaf photo, get the disease prediction and advice.

Run:  streamlit run app.py
"""
import json
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from common import IMG_SIZE, MEAN, STD, build_model
from gradcam import grad_cam, overlay

MODEL_DIR = Path("models")
CONF_THRESHOLD = 0.60

st.set_page_config(page_title="Leaf Disease Detector", page_icon="🍃")


@st.cache_resource
def load_model():
    names = json.loads((MODEL_DIR / "class_names.json").read_text())
    model = build_model(len(names), pretrained=False)
    model.load_state_dict(torch.load(MODEL_DIR / "model.pt", map_location="cpu"))
    model.eval()
    return model, names


@st.cache_data
def load_treatments():
    return json.loads(Path("treatments.json").read_text())


PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def pretty(name: str) -> str:
    return name.replace("___", " - ").replace("_", " ").strip()


def predict(model, names, img: Image.Image, k: int = 3):
    x = PREPROCESS(img.convert("RGB")).unsqueeze(0)
    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    elapsed = time.perf_counter() - start
    top = torch.topk(probs, k=min(k, len(names)))
    return [(names[i], p.item()) for p, i in zip(top.values, top.indices)], elapsed


def advice_for(label: str, treatments: dict) -> dict:
    if label in treatments:
        return treatments[label]
    if label.lower().endswith("healthy"):
        return treatments["_healthy"]
    return treatments["_default"]


st.title("🍃 Leaf Disease Detector")
st.caption("Upload a clear photo of a single leaf, or take one with your camera.")

if not (MODEL_DIR / "model.pt").exists():
    st.error("Model not found. Train it first: `python train.py --data <dataset> --out models`")
    st.stop()

model, class_names = load_model()
treatments = load_treatments()

tab_upload, tab_camera = st.tabs(["Upload photo", "Use camera"])
with tab_upload:
    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
with tab_camera:
    captured = st.camera_input("Take a photo of the leaf")

source = uploaded or captured
if source is not None:
    # Phone photos carry an EXIF rotation flag; apply it so the leaf is upright.
    image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    st.image(image, caption="Input image")

    results, elapsed = predict(model, class_names, image)
    label, conf = results[0]

    st.subheader(pretty(label))
    st.metric("Confidence", f"{conf * 100:.1f}%")
    st.caption(f"Inference time: {elapsed * 1000:.0f} ms")

    if conf < CONF_THRESHOLD:
        st.warning("Low confidence. Retake the photo in good light with one leaf filling the "
                   "frame, and treat this result as uncertain.")

    info = advice_for(label, treatments)
    st.markdown(f"**About:** {info['summary']}")
    st.markdown("**Suggested actions**")
    for step in info["actions"]:
        st.markdown(f"- {step}")

    with st.expander("Why this prediction? (Grad-CAM heatmap)"):
        x = PREPROCESS(image).unsqueeze(0)
        cam, _ = grad_cam(model, x, class_names.index(label))
        st.image(overlay(image.resize((IMG_SIZE, IMG_SIZE)), cam),
                 caption="Warmer colours = regions that influenced the prediction most")

    with st.expander("Top predictions"):
        for name, p in results:
            st.write(f"{pretty(name)}: {p * 100:.1f}%")

    st.info("This tool gives decision support only. Confirm with a local agriculture expert "
            "before applying any chemical treatment.")
