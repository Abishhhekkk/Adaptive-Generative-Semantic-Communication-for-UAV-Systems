# Dashboard demonstration

This is the initial Streamlit interface for the project demonstration. It provides
an image picker and controls for SNR, Raspberry Pi load, priority, and packet loss.

The dashboard is a UI scaffold: it does not run the controller or model inference
yet. The Run button stays disabled until the inference adapter and model artifacts
are connected. It shows no placeholder predictions or invented metrics.

## Run locally on Ubuntu

From the repository root:

```bash
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Streamlit currently supports Python 3.11–3.15, including the project's Python 3.14
environment. See the [Streamlit installation guide](https://docs.streamlit.io/get-started/installation/command-line).

## Planned connection

Once the final checkpoints and receiver metadata are available, connect the page to
the adaptive controller and receiver wrapper. Then enable the Run button and show
the selected encoder, latent size, confidence threshold, prediction or rejection,
fallback result, transmitted bits, and Pi latency.

The channel display must continue to identify AWGN and packet loss as simulations.
The JPEG threshold fallback must be labeled as an approximation, not LDPC.
