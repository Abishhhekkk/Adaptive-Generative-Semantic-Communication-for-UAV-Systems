# Adaptive Semantic Communication mission console

Minimal Streamlit dashboard for the existing Raspberry Pi-to-ground demo.
The laptop hosts the ground-station receiver and dashboard. A small, token-
protected agent on the Pi runs the project's existing send_to_ground.py.

## Start on the ground-station laptop

From the repository root, in two separate terminals:

    source .venv/bin/activate
    python ground_station/server.py --models checkpoints --host 0.0.0.0 --port 8765

    source .venv/bin/activate
    python -m pip install -r dashboard/requirements.txt
    python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501

Use the laptop's current Wi-Fi IPv4 address in the dashboard's Ground station
field and in the Pi agent command below.

## Start the agent on the Pi

Copy pi_deployment/pi_agent.py beside the already working send_to_ground.py in
~/pi_export/. Confirm that the controller table and ONNX model files are also
in ~/pi_export/. Then run:

    source ~/semcom-venv/bin/activate
    python ~/pi_export/pi_agent.py \
      --ground-server http://<LAPTOP_WIFI_IP>:8765 \
      --models ~/pi_export \
      --table ~/pi_export/controller_table_capacity_candidate.csv

The Pi prints a temporary dashboard access token. In the dashboard, enter the
Pi's current LAN address as http://<PI_WIFI_IP>:8766 and paste the token.
Keep both devices on the same trusted private Wi-Fi network.

For the optional measured CPU stress buttons, install stress-ng on the Pi:

    sudo apt update
    sudo apt install stress-ng

The dashboard allows at most three workers and a 60-second stress run. The Pi
agent accepts only the fixed inference and stress operations; it does not accept
arbitrary shell commands.

## What the dashboard controls and measures

- The Pi runs the selected encoder and sends the quantized semantic payload to
  the ground station over HTTP on the LAN.
- For this dashboard demo, the uploaded test image is first delivered to the Pi
  over the LAN as test input; it is not counted as part of the modeled
  Pi-to-ground semantic-channel payload.
- SNR and packet-loss inputs are simulated by the ground-station server.
- The normal/high controller load and constrained/roomy receiver capacity are
  lookup-table scenarios. They are not live resource classification.
- CPU utilization is read from /proc/stat on the Pi. The stress buttons start
  and stop a bounded stress-ng process.
- The dashboard shows the selected encoder, k, receiver, m, tau, final class,
  confidence, measured timings, payload bits, and fallback outcome.
- JPEG fallback uses the project's documented threshold approximation, not
  LDPC. HTTP headers and base64 expansion are excluded from nominal bit counts.

The agent binds to the LAN interface so the dashboard can reach it. Use it only
on a trusted private network and stop it with Ctrl+C after the demonstration.
