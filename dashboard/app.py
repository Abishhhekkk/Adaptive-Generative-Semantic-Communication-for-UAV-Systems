"""UI starter for the adaptive semantic communication demonstration.

This page intentionally does not run inference yet. The controller/model adapter
will be connected after the model artifacts and final Day 3 settings are available.
"""
from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="Adaptive Semantic Communication",
    page_icon="📡",
    layout="wide",
)

st.title("Adaptive Semantic Communication")
st.write(
    "Explore how link conditions and task priority will guide image transmission "
    "and fallback decisions."
)

with st.sidebar:
    st.header("Demo settings")
    image_file = st.file_uploader(
        "Choose an image",
        type=("png", "jpg", "jpeg"),
        help="A camera is not needed; select an image file from your computer.",
    )
    snr_db = st.selectbox("Link SNR (dB)", (-5, 0, 5, 10, 15, 20), index=3)
    load = st.selectbox("Raspberry Pi load", ("normal", "high"))
    priority = st.selectbox("Priority", ("accuracy", "latency"))
    packet_loss = st.slider(
        "Packet-loss probability",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
    )
    st.button("Run demonstration", disabled=True, use_container_width=True)

image_panel, result_panel = st.columns((1, 1))

with image_panel:
    st.subheader("Input image")
    if image_file is None:
        st.info("Choose an image in the left panel to preview it here.")
    else:
        st.image(image_file, caption=image_file.name)

with result_panel:
    st.subheader("Run status")
    st.warning(
        "Dashboard foundation only. The controller and model inference are not "
        "connected yet, so this page does not produce predictions."
    )
    st.caption(
        "The Run button will be enabled after the receiver adapter and model "
        "artifacts are available."
    )

st.subheader("Selected conditions")
condition_cols = st.columns(4)
condition_cols[0].metric("SNR", f"{snr_db} dB")
condition_cols[1].metric("Pi load", load.title())
condition_cols[2].metric("Priority", priority.title())
condition_cols[3].metric("Packet loss", f"{packet_loss:.0%}")

st.subheader("Results preview")
result_cols = st.columns(4)
result_cols[0].metric("Encoder / k", "Pending")
result_cols[1].metric("Prediction", "Pending")
result_cols[2].metric("Confidence", "Pending")
result_cols[3].metric("Latency", "Pending")

st.caption(
    "The planned results include the controller choice, accept/reject decision, "
    "fallback outcome, bits sent, and measured latency."
)

with st.expander("Channel and measurement notes"):
    st.write(
        "The demonstration will use simulated AWGN and packet loss. The current "
        "JPEG fallback is a documented threshold approximation, not an LDPC "
        "implementation or a real wireless transmission. Pi latency is measured "
        "on the device; any energy value will be labeled as an estimate unless "
        "power is measured directly."
    )
