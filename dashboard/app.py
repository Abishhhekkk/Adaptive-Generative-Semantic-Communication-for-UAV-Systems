"""Minimal dashboard for the Pi-to-ground semantic communication demo."""
from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st


st.set_page_config(
    page_title="Adaptive Semantic Communication | Mission Console",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

STYLES = """
<style>
:root { --ink:#172033; --muted:#718096; --line:#e4eaf1; --paper:#f6f8fb;
        --navy:#10243a; --blue:#3166d4; --teal:#139a91; --amber:#b7791f; }
html, body, [class*="css"] { font-family:Inter,'Segoe UI',system-ui,sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.15rem; }
h1,h2,h3 { font-family:Inter,'Segoe UI',system-ui,sans-serif; letter-spacing:-.035em; color:var(--ink); }
h1 { font-size:2rem !important; font-weight:800 !important; margin:0 0 .1rem 0; }
h2 { font-size:1.2rem !important; font-weight:700 !important; }
h3 { font-size:1rem !important; font-weight:700 !important; }
p, .stCaption { color:var(--muted); }
.brand-kicker { color:#52708b; font-size:.68rem; font-weight:700; letter-spacing:.15em;
                 text-transform:uppercase; margin-bottom:.45rem; }
.subtitle { color:#637387; font-size:.95rem; margin:.15rem 0 1.25rem; }
.panel { background:#fff; border:1px solid var(--line); border-radius:14px;
         padding:1rem 1.15rem; box-shadow:0 2px 8px rgba(20,42,68,.025); }
.status-pill { display:inline-flex; align-items:center; gap:.42rem; border-radius:999px;
               padding:.34rem .68rem; font-size:.76rem; font-weight:600; border:1px solid var(--line);
               background:#fff; color:#536274; }
.status-dot { width:7px; height:7px; border-radius:50%; display:inline-block; }
.online { background:#e9f7f3; color:#19766f; border-color:#c8eae1; }
.online .status-dot { background:#21a18f; }
.offline { background:#fff4ed; color:#a65c2b; border-color:#f3ddcd; }
.offline .status-dot { background:#d77a3c; }
.section-label { color:#66778b; font-size:.7rem; font-weight:700; letter-spacing:.12em;
                 text-transform:uppercase; margin:.15rem 0 .7rem; }
.flow-step { background:#fff; border:1px solid var(--line); border-radius:12px; padding:.82rem;
             min-height:84px; }
.flow-name { font-size:.83rem; font-weight:700; color:var(--ink); }
.flow-meta { font-size:.72rem; color:var(--muted); margin-top:.28rem; }
.tiny-note { color:#728196; font-size:.77rem; line-height:1.45; }
.result-hero { background:linear-gradient(120deg,#10243a,#173b5b); color:#fff; padding:1.25rem 1.4rem;
               border-radius:16px; min-height:150px; }
.result-hero .eyebrow { color:#9fb9d1; font-size:.68rem; font-weight:700; letter-spacing:.13em; }
.result-hero .prediction { color:#fff; font:800 2rem Inter,'Segoe UI',sans-serif; margin:.38rem 0 .25rem; }
.result-hero .result-meta { color:#d1deea; font-size:.85rem; }
.stButton > button { border-radius:9px; font-weight:600; min-height:2.55rem; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:12px;
                               padding:.7rem .85rem; }
div[data-testid="stMetricLabel"] { color:#718096; font-size:.74rem; }
div[data-testid="stMetricValue"] { color:#172033; font-family:Inter,'Segoe UI',system-ui,sans-serif; font-size:1.45rem; }
.stAlert { border-radius:10px; }
hr { border-color:var(--line); }
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)

SNR_OPTIONS = (-5, 0, 5, 10, 15, 20)
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def request_json(url: str, token: str = "", payload: dict | None = None,
                 timeout: float = 2.5) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Demo-Token"] = token
    request = Request(url, data=data, headers=headers,
                      method="GET" if data is None else "POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {"error": str(exc)}
        raise RuntimeError(body.get("error", str(exc))) from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(str(exc)) from exc


def pill(label: str, online: bool) -> str:
    cls = "online" if online else "offline"
    state = "Ready" if online else "Offline"
    return (
        f'<span class="status-pill {cls}"><span class="status-dot"></span>'
        f'{html.escape(label)} · {state}</span>'
    )


if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "history" not in st.session_state:
    st.session_state.history = []
if "last_notice" not in st.session_state:
    st.session_state.last_notice = ""


with st.sidebar:
    st.markdown('<div class="brand-kicker">Adaptive Semantic Communication · Demo controls</div>', unsafe_allow_html=True)
    st.subheader("Connections")
    pi_url = st.text_input(
        "Raspberry Pi agent",
        value="http://raspberrypi.local:8766",
        help="Enter the Pi's current LAN address if raspberrypi.local does not resolve.",
    ).rstrip("/")
    token = st.text_input("Pi access token", type="password")
    ground_url = st.text_input(
        "Ground station",
        value="http://10.0.0.118:8765",
        help="Used for a direct health check. The Pi agent is configured with this URL when it starts.",
    ).rstrip("/")

    st.divider()
    st.subheader("Mission and link scenario")
    image_file = st.file_uploader(
        "Mission image", type=("png", "jpg", "jpeg"),
        help="The dashboard uploads this test image to the Pi agent. The Pi encodes it and sends the semantic payload to the ground station.",
    )
    snr_db = st.selectbox("Simulated link SNR", SNR_OPTIONS, index=3, format_func=lambda x: f"{x} dB")
    packet_loss = st.slider(
        "Simulated semantic packet loss", 0.0, 1.0, 0.0, 0.05,
        help="Applied by the ground-station server; this does not change the physical Wi-Fi link.",
    )
    priority = st.segmented_control(
        "Mission priority", options=("accuracy", "latency"), default="accuracy",
    )
    load = st.segmented_control(
        "Controller load profile", options=("normal", "high"), default="normal",
        help="A lookup-table scenario. It is separate from live CPU utilization below.",
    )
    capacity = st.segmented_control(
        "Ground receiver capacity", options=("constrained", "roomy"), default="constrained",
    )

    st.divider()
    st.subheader("Measured Pi CPU load")
    workers = st.selectbox("Stress workers", (1, 2, 3), index=1)
    stress_seconds = st.selectbox("Stress duration", (15, 30, 45, 60), index=1)
    stress_col_a, stress_col_b = st.columns(2)
    start_stress = stress_col_a.button("Start stress", use_container_width=True)
    stop_stress = stress_col_b.button("Stop", use_container_width=True)
    st.caption("Bounded stress-ng workload on the Pi. CPU utilization is measured from the Pi.")

    run_clicked = st.button(
        "Run transmission", type="primary", use_container_width=True,
        disabled=(image_file is None or not token),
    )

    with st.expander("What is simulated?"):
        st.caption(
            "HTTP carries the request over your LAN. SNR, AWGN, packet loss, and "
            "the JPEG threshold fallback are simulated. Load and capacity are "
            "selected controller scenarios; the Pi CPU reading is live."
        )


st.markdown('<div class="brand-kicker">Mission-aware semantic communication · UAV to ground</div>',
            unsafe_allow_html=True)
st.title("Transmission console")
st.markdown(
    '<div class="subtitle">Run the encoder on the Raspberry Pi, pass a compact semantic '
    'payload through the configured channel scenario, and inspect the ground decision.</div>',
    unsafe_allow_html=True,
)

pi_status = None
pi_error = ""
ground_status = None
ground_error = ""
try:
    pi_status = request_json(f"{pi_url}/health", timeout=1.5)
except RuntimeError as exc:
    pi_error = str(exc)
try:
    ground_status = request_json(f"{ground_url}/health", timeout=1.5)
except RuntimeError as exc:
    ground_error = str(exc)

pi_ready = bool(pi_status and pi_status.get("status") == "ready")
ground_ready = bool(ground_status and ground_status.get("status") == "ready")
cpu_live = pi_status.get("cpu_utilization_percent") if pi_status else None
stress_status = pi_status.get("stress", {}) if pi_status else {}
stress_label = (
    f"Active · {stress_status.get('workers')} workers"
    if stress_status.get("active") else "Off"
)

status_cols = st.columns((1, 1, 1, 1, 1.55))
with status_cols[0]:
    st.markdown('<div class="section-label">Pi agent</div>', unsafe_allow_html=True)
    st.markdown(pill("Raspberry Pi", pi_ready), unsafe_allow_html=True)
with status_cols[1]:
    st.markdown('<div class="section-label">Receiver</div>', unsafe_allow_html=True)
    st.markdown(pill("Ground station", ground_ready), unsafe_allow_html=True)
with status_cols[2]:
    st.markdown('<div class="section-label">Live Pi CPU</div>', unsafe_allow_html=True)
    st.metric("Utilization", f"{cpu_live:.0f}%" if isinstance(cpu_live, (int, float)) else "—")
with status_cols[3]:
    st.markdown('<div class="section-label">Measured stress</div>', unsafe_allow_html=True)
    st.metric("Pi workload", stress_label)
with status_cols[4]:
    st.markdown('<div class="section-label">Scenario settings</div>', unsafe_allow_html=True)
    st.markdown(
        f'<span class="status-pill">SNR {snr_db} dB · {packet_loss:.0%} simulated loss</span>',
        unsafe_allow_html=True,
    )

if pi_error:
    st.warning(f"Pi agent is not reachable: {pi_error}. Start the Pi agent and confirm both devices are on the same LAN.")
if ground_error:
    st.warning(f"Ground station is not reachable: {ground_error}. Start its server on the laptop.")
agent_ground = pi_status.get("ground_station", "").rstrip("/") if pi_status else ""
if pi_ready and ground_url and agent_ground and agent_ground != ground_url.rstrip("/"):
    st.warning(
        f"The Pi agent is configured to send to {agent_ground}, but the dashboard health check "
        f"is using {ground_url.rstrip('/')}. Update the Pi agent's --ground-server setting if needed."
    )

if start_stress:
    if not pi_ready or not token:
        st.error("Connect to the Pi agent and enter its access token first.")
    else:
        try:
            stress_response = request_json(
                f"{pi_url}/stress", token,
                {"action": "start", "workers": workers, "seconds": stress_seconds},
                timeout=4.0,
            )
            st.session_state.last_notice = (
                f"Pi CPU stress started ({stress_response.get('workers')} workers, "
                f"up to {stress_response.get('seconds')} seconds)."
            )
            st.rerun()
        except RuntimeError as exc:
            st.error(f"Could not start Pi stress workload: {exc}")

if stop_stress:
    if not pi_ready or not token:
        st.error("Connect to the Pi agent and enter its access token first.")
    else:
        try:
            request_json(f"{pi_url}/stress", token, {"action": "stop"}, timeout=4.0)
            st.session_state.last_notice = "Pi CPU stress stopped."
            st.rerun()
        except RuntimeError as exc:
            st.error(f"Could not stop Pi stress workload: {exc}")

if st.session_state.last_notice:
    st.success(st.session_state.last_notice)
    st.session_state.last_notice = ""

st.markdown('<div class="section-label">System path</div>', unsafe_allow_html=True)
f1, arrow1, f2, arrow2, f3 = st.columns((1, .18, 1, .18, 1))
with f1:
    st.markdown('<div class="flow-step"><div class="flow-name">01 · Pi encoder</div>'
                '<div class="flow-meta">Image test input · select E and k · quantize features</div></div>',
                unsafe_allow_html=True)
with arrow1:
    st.markdown("<div style='text-align:center;padding-top:1.35rem;color:#9aa8b6'>→</div>",
                unsafe_allow_html=True)
with f2:
    st.markdown('<div class="flow-step"><div class="flow-name">02 · Link model</div>'
                '<div class="flow-meta">Real LAN transport · simulated channel effects</div></div>',
                unsafe_allow_html=True)
with arrow2:
    st.markdown("<div style='text-align:center;padding-top:1.35rem;color:#9aa8b6'>→</div>",
                unsafe_allow_html=True)
with f3:
    st.markdown('<div class="flow-step"><div class="flow-name">03 · Ground receiver</div>'
                '<div class="flow-meta">Infer · calibrate confidence · accept or fallback</div></div>',
                unsafe_allow_html=True)

st.write("")
left, right = st.columns((1, 1.2), gap="large")
with left:
    st.markdown('<div class="section-label">Input image</div>', unsafe_allow_html=True)
    if image_file is None:
        st.markdown('<div class="panel tiny-note">Upload an image in the control panel to begin. '
                    'The Pi will resize it to the model input size before encoding.</div>',
                    unsafe_allow_html=True)
    else:
        st.image(image_file, caption=image_file.name, use_container_width=True)
        if image_file.size > MAX_IMAGE_BYTES:
            st.error("Choose an image under 8 MB for this demo.")

with right:
    st.markdown('<div class="section-label">Latest mission result</div>', unsafe_allow_html=True)
    if run_clicked:
        if image_file is None:
            st.error("Upload an image first.")
        elif image_file.size > MAX_IMAGE_BYTES:
            st.error("Image exceeds the 8 MB demo limit.")
        elif not pi_ready:
            st.error("The Pi agent is offline. Start it, then refresh the page.")
        elif not ground_ready:
            st.error("The ground station is offline. Start it, then refresh the page.")
        else:
            request_payload = {
                "image_name": image_file.name,
                "image_b64": base64.b64encode(image_file.getvalue()).decode("ascii"),
                "snr_db": snr_db,
                "packet_loss": packet_loss,
                "load": load,
                "priority": priority,
                "receiver_capacity": capacity,
                "seed": 42,
            }
            with st.spinner("Encoding on the Pi and waiting for the ground-station result…"):
                try:
                    result = request_json(
                        f"{pi_url}/run", token, request_payload, timeout=120.0,
                    )
                    st.session_state.last_result = result
                    row = result.get("controller") or {}
                    hist = {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Prediction": result.get("final_prediction", "—"),
                        "Encoder / k": f"{row.get('encoder', '—')} / {row.get('k', '—')}",
                        "Bits": result.get("nominal_bits", "—"),
                        "Pi → ground (ms)": result.get("total_pi_to_ground_ms", "—"),
                    }
                    st.session_state.history.insert(0, hist)
                    st.session_state.history = st.session_state.history[:8]
                except RuntimeError as exc:
                    st.error(f"Transmission failed: {exc}")

    result = st.session_state.last_result
    if not result:
        st.markdown('<div class="panel tiny-note">Results will appear here after a run. '
                    'The interface sends the image to the Pi agent; inference is not performed in the dashboard.</div>',
                    unsafe_allow_html=True)
    else:
        semantic = result.get("semantic") or {}
        fallback = result.get("fallback")
        prediction = result.get("final_prediction", "REJECT")
        if fallback:
            confidence = fallback.get("confidence")
        elif semantic.get("accepted"):
            confidence = semantic.get("confidence")
        else:
            confidence = None
        conf_text = f"{float(confidence):.1%} confidence" if confidence is not None else "No prediction returned"
        if fallback:
            route = "JPEG fallback" if fallback.get("prediction") != "REJECT" else "Fallback erased · no answer"
        elif semantic.get("accepted"):
            route = "Semantic prediction accepted"
        else:
            route = "Semantic prediction rejected"

        st.markdown(
            f'<div class="result-hero"><div class="eyebrow">FINAL CLASSIFICATION</div>'
            f'<div class="prediction">{html.escape(str(prediction).title())}</div>'
            f'<div class="result-meta">{html.escape(route)} · {html.escape(conf_text)}</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        row = result.get("controller") or {}
        chosen_cols = st.columns(4)
        chosen_cols[0].metric("Pi encoder · k", f"{row.get('encoder', '—')} · {row.get('k', '—')}")
        chosen_cols[1].metric("Ground receiver · m", f"{row.get('receiver', '—')} · {row.get('m', '—')}")
        chosen_cols[2].metric("Threshold τ", f"{float(row['tau']):.3f}" if row.get("tau") is not None else "—")
        chosen_cols[3].metric("Nominal bits", f"{result.get('nominal_bits', '—')}")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Pi encoder", f"{result.get('encoder_ms', '—')} ms")
        metric_cols[1].metric("Pi → ground total", f"{result.get('total_pi_to_ground_ms', '—')} ms")
        metric_cols[2].metric(
            "Measured Pi CPU during run",
            f"{result['cpu_utilization_during_percent']:.0f}%"
            if isinstance(result.get("cpu_utilization_during_percent"), (int, float)) else "—",
        )
        metric_cols[3].metric("Fallback", "Used" if fallback else "Not used")
        with st.expander("Run details"):
            st.json({
                "controller": result.get("controller"),
                "semantic": semantic,
                "fallback": fallback,
                "Pi CPU stress": result.get("stress"),
                "channel note": semantic.get("channel_note"),
                "stdout": result.get("stdout"),
            })

if st.session_state.history:
    st.write("")
    st.markdown('<div class="section-label">Recent runs · this session</div>', unsafe_allow_html=True)
    st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)

st.divider()
st.markdown(
    '<div class="tiny-note">Experimental scope: the image encoder runs on the Raspberry Pi. '
    'For this dashboard demo, the uploaded test image is first delivered to the Pi over the LAN; '
    'the modeled Pi-to-ground payload is the compact semantic vector. '
    'The laptop runs the ground receiver. SNR, packet loss, AWGN and JPEG threshold behavior '
    'are simulated; this dashboard does not measure RF signal quality. The load profile is a '
    'controller scenario, while CPU utilization and optional stress-ng are measured on the Pi.</div>',
    unsafe_allow_html=True,
)
