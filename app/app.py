"""Aerial Object Classification & Detection - Streamlit app.
Run from the project root:  streamlit run app/app.py
"""
import streamlit as st
from PIL import Image, UnidentifiedImageError
import inference as inf
import ui

st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️", layout="wide")
st.title("🛰️ Aerial Object Classification & Detection")
st.caption("Is it a bird or a drone? Upload an image to classify it and to locate every bird and drone in it.")

classifiers = inf.available_classifiers()
detector = inf.detector_path()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Task", ["Classification + Detection", "Classification only", "Detection only"])
    do_classify = mode != "Detection only"
    do_detect = mode != "Classification only"

    classifier_path = None
    if do_classify:
        if classifiers:
            choice = st.selectbox("Classifier", list(classifiers))
            classifier_path = classifiers[choice]
        else:
            st.error("No .keras models found in models/")
    conf = 0.25
    if do_detect:
        conf = st.slider("Detection confidence threshold", 0.05, 0.90, 0.25, 0.05)

    st.divider()
    with st.expander("Model performance"):
        ui.show_performance()
    st.caption("Inference runs on CPU. The first prediction loads the model and can take a little while.")

files = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if not files:
    st.info("Upload a JPG or PNG to get started.")
else:
    for f in files:
        try:
            image = Image.open(f)
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error(f"Could not read {f.name} as an image.")
            continue
        ui.render_image(image, f.name, do_classify, do_detect, classifier_path, detector, conf)
        st.divider()
