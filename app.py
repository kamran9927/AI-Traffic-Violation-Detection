import tempfile
import pandas as pd
import streamlit as st
from detect import stream_video

st.set_page_config(page_title="Traffic Violation Detection", layout="wide")
st.title("AI-Based Traffic Violation Detection System")

st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model path", "runs/helmet/weights/best.pt")
conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)

uploaded = st.file_uploader("Traffic video upload karo", type=["mp4", "avi", "mov"])

if uploaded and st.button("Detect Violations"):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(uploaded.read())
    tmp.close()

    frame_box = st.empty()
    bar = st.progress(0.0)
    violations, total = {}, 0

    for frame, violations, total, progress in stream_video(tmp.name, model_path, conf, "output.mp4"):
        frame_box.image(frame, channels="RGB", use_container_width=True)
        bar.progress(min(progress, 1.0))

    col1, col2 = st.columns(2)
    col1.metric("Total objects tracked", total)
    col2.metric("Helmet violations", len(violations))

    if violations:
        df = pd.DataFrame(list(violations.values()))
        st.dataframe(df, use_container_width=True)
        st.download_button("Download violation log (CSV)", df.to_csv(index=False), "violations.csv", "text/csv")
    else:
        st.success("NO Violation Detected")

    with open("output.mp4", "rb") as f:
        st.download_button("Download annotated video", f, "output.mp4", "video/mp4")
