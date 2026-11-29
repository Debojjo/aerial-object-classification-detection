"""Streamlit rendering for one uploaded image."""
import json
import pandas as pd
import streamlit as st
from PIL import Image
import inference as inf


@st.cache_resource(show_spinner=False)
def get_classifier(path_str):
    return inf.load_classifier(path_str)


@st.cache_resource(show_spinner=False)
def get_detector(path_str):
    return inf.load_detector(path_str)


def render_image(image: Image.Image, name, do_classify, do_detect, classifier_path, detector_path, conf):
    st.subheader(name)
    n_cols = 1 + int(do_classify) + int(do_detect)
    cols = st.columns(n_cols)
    cols[0].image(image, caption=f"Input ({image.width}x{image.height})", width="stretch")
    i = 1

    if do_classify:
        with cols[i]:
            st.markdown("**Classification**")
            if classifier_path is None:
                st.error("No classifier model found in the models/ folder.")
            else:
                with st.spinner("Classifying..."):
                    model = get_classifier(str(classifier_path))
                    label, confidence, p_drone = inf.classify(model, image)
                st.metric("Prediction", label)
                st.caption(f"Confidence: {confidence:.1%}")
                st.progress(min(max(p_drone, 0.0), 1.0), text=f"P(drone) = {p_drone:.1%}   |   P(bird) = {1 - p_drone:.1%}")
        i += 1

    if do_detect:
        with cols[i]:
            st.markdown("**Detection (YOLOv8)**")
            if detector_path is None:
                st.error("models/yolov8n_aerial.pt not found. Copy the YOLO weights into the models/ folder.")
            else:
                with st.spinner("Detecting..."):
                    det_model = get_detector(str(detector_path))
                    annotated, dets = inf.detect(det_model, image, conf)
                st.image(annotated, caption=f"{len(dets)} object(s) found at confidence >= {conf:.2f}", width="stretch")
                if dets:
                    counts = pd.Series([d["class"] for d in dets]).value_counts()
                    st.write("  |  ".join(f"**{k}**: {v}" for k, v in counts.items()))
                    st.dataframe(pd.DataFrame(dets), width="stretch", hide_index=True)
                else:
                    st.warning("Nothing detected. Try lowering the confidence threshold in the sidebar.")


def show_performance():
    """Test-set numbers from the saved reports, shown in the sidebar."""
    shown = False
    try:
        res = json.loads((inf.REPORTS / "results.json").read_text())
        df = pd.DataFrame(res).T[["test_accuracy", "test_precision", "test_recall", "test_f1"]].astype(float).round(3)
        st.caption("Classifiers (test set)")
        st.dataframe(df, width="stretch")
        shown = True
    except Exception:
        pass
    try:
        y = json.loads((inf.REPORTS / "yolov8n_aerial_metrics.json").read_text())
        st.caption("YOLOv8n detector (test set)")
        st.write(f"mAP50 **{y['test_mAP50']:.3f}**  |  mAP50-95 **{y['test_mAP50-95']:.3f}**")
        shown = True
    except Exception:
        pass
    if not shown:
        st.caption("No saved reports found yet.")
