# Adaptive Generative Semantic Communication for Resource-Constrained UAV Edge Devices

**ECE 527/627 — Final Project | University of Massachusetts Amherst | December 2026**

**Authors:** Abishek Thirunavukkarasu and Sanjay Kumar Palanivelu

---

## 1. Project Overview

Unmanned aerial vehicles (UAVs) are increasingly used in inspection, surveillance, and search-and-rescue missions. In these applications, transmitting every pixel of an image may be unnecessary. The ground station often needs task-relevant information, such as the object or class present in an image, rather than a perfect reconstruction of the original image.

This project develops an **adaptive semantic communication system** for a resource-constrained UAV edge device.

A Raspberry Pi 3B+ represents the UAV's onboard computing platform. It extracts compact, task-relevant features from an image and transmits them through a simulated wireless channel. A ground station receives the features and performs classification using a lightweight neural receiver.

An adaptive controller selects the encoder, transmitted feature dimensions, receiver configuration, and confidence threshold according to the configured operating scenario.

The system is evaluated using CIFAR-10 image classification, simulated additive white Gaussian noise (AWGN), and packet loss.

The central research question is:

> How can a system dynamically decide what to compute locally, how much task-relevant information to transmit, and how much receiver-side inference to perform while maintaining reliable classification under computational and wireless constraints?

---

## 2. System Architecture

The system consists of two main endpoints:

- **UAV edge device:** Raspberry Pi 3B+ performs local feature extraction, selects the transmission configuration, and prepares the semantic payload.
- **Ground inference station:** Receives the semantic payload, simulates channel effects, performs classification, evaluates prediction confidence, and manages fallback or rejection.

### End-to-end communication flow

1. An input image is provided to the Raspberry Pi.
2. The scenario monitor identifies the configured SNR, Pi workload, mission priority, and receiver capacity.
3. The policy agent selects an encoder, latent dimension count, receiver, number of samples, and confidence threshold.
4. The encoder converts the image into a 64-dimensional semantic representation.
5. The selected latent dimensions are power-normalized and quantized to 8 bits per dimension.
6. The semantic payload is transmitted to the ground station over HTTP.
7. The channel agent applies simulated AWGN and packet loss.
8. The receiver performs classification using the received representation.
9. The reliability agent evaluates the calibrated prediction confidence.
10. If confidence is sufficient, the classification is accepted.
11. Otherwise, the recovery agent requests JPEG fallback when the simulated channel permits it.
12. If the fallback is unavailable, the system abstains rather than returning a fallback classification.

**Important:** HTTP communication between the Raspberry Pi and ground station is real in the LAN demonstration. Wireless channel effects are simulated.

---

## 3. Adaptive System Components

The implementation is organized into cooperating software agents. These are conventional software modules with defined observations, decisions, and actions; they are not language-model agents.

| Agent | Location | Responsibility |
|---|---|---|
| Scenario Monitor | Raspberry Pi | Reads configured SNR, workload, priority, and receiver capacity |
| Policy Agent | Raspberry Pi | Selects encoder, latent size, receiver, sample count, and confidence threshold |
| Encoder Agent | Raspberry Pi | Extracts and quantizes semantic features |
| JPEG Agent | Raspberry Pi | Prepares the conventional fallback payload |
| Channel Agent | Ground station | Simulates AWGN and packet loss |
| Receiver Agent | Ground station | Performs semantic classification |
| Reliability Agent | Ground station | Evaluates confidence and decides whether to accept a prediction |
| Recovery Agent | Ground station | Handles JPEG fallback or abstention |
| Table Builder | Offline | Builds controller decisions using validation data |
| Oracle Evaluator | Offline | Calculates a label-aware upper-bound benchmark |

### Adaptive decision variables

The controller selects:

| Variable | Meaning | Available settings |
|---|---|---|
| E | Semantic encoder | Small or full CNN |
| k | Number of transmitted latent dimensions | 16, 32, 48, 64 |
| Receiver | Ground-side classifier | Plain, wide plain, cVAE, free-bits cVAE |
| m | Number of receiver samples | 1, 2, 4, 8 |
| τ | Confidence threshold | Validation-derived threshold |

The controller is implemented as a lookup policy. Its decisions are built offline from validation data and read by the Raspberry Pi at runtime.

---

## 4. Semantic Encoder and Communication Channel

### 4.1 Semantic encoders

Two CNN encoder configurations are implemented:

- **Full encoder:** Prioritizes classification accuracy.
- **Small encoder:** Reduces computation and inference latency on the Raspberry Pi.

Both encoders generate a shared 64-dimensional latent representation.

Only the first k dimensions are transmitted. Each dimension is represented using 8 bits.

Therefore:

\[
B_{\text{semantic}} = 8k
\]

| Latent dimensions (k) | Semantic payload |
|---:|---:|
| 16 | 128 bits |
| 32 | 256 bits |
| 48 | 384 bits |
| 64 | 512 bits |

The transmitted representation is power-normalized under a fixed total-power constraint before channel noise is applied.

### 4.2 Wireless channel

The simulated communication channel includes:

- Additive white Gaussian noise (AWGN).
- Signal-to-noise ratio (SNR) variations.
- Bernoulli packet loss.
- Fixed total transmission power.

The evaluated SNR values are:

\[
\gamma \in \{-5,0,5,10,15,20\}\text{ dB}
\]

The packet-loss probabilities are:

\[
p \in \{0,0.05,0.10,0.20\}
\]

Rayleigh fading was considered during the project but was not included in the final implementation.

---

## 5. Ground Receiver and Generative Models

Four receiver families were evaluated.

| Receiver | Description |
|---|---|
| Plain | Deterministic MLP classifier |
| Plain Wide | Larger MLP with parameter count matched to the cVAE inference model |
| cVAE | Conditional variational autoencoder that estimates missing latent information |
| cVAE Free-Bits | cVAE variant using a free-bits KL regularization strategy to reduce posterior collapse |

The conditional VAE attempts to infer information missing from the received semantic representation using a learned conditional prior.

The receiver sample count m controls the number of generative samples used during inference.

The project investigates whether generative inference improves classification accuracy enough to justify its computational cost.

### Calibration and reliability

Temperature scaling is applied separately for each SNR value using validation data.

The receiver produces calibrated class probabilities. The reliability agent evaluates the maximum predicted probability:

\[
c = \max_j \bar{p}_j
\]

The semantic prediction is accepted when:

\[
c \geq \tau
\]

Otherwise, the system invokes the recovery mechanism.

---

## 6. Conventional JPEG Fallback

A conventional JPEG quality-75 transmission path is implemented as a fallback.

- Average payload: approximately 7,350 bits per image.
- Images are transmitted in 256-byte blocks.
- Below 0 dB, every block is erased.
- At or above 0 dB, every block is assumed to arrive intact.

This is a simplified hard-threshold block-error model.

**It is not an implementation of LDPC coding.** Forward error correction overhead is not included in the comparison.

A matched-bit-budget JPEG experiment was also performed to compare JPEG and semantic communication under similar transmission budgets.

---

## 7. Experimental Setup

### Dataset

CIFAR-10 is used for the image-classification task.

It contains 10 classes of 32 × 32 images.

### Data split

The official CIFAR-10 training partition is divided using a fixed random permutation with seed 42:

- Training: 45,000 images.
- Validation: 5,000 images.

Receiver studies use all 5,000 validation images.

System-level experiments use a balanced subset of 1,000 validation images, with 100 images per class.

Per-image channel seeds are fixed to ensure that competing policies experience the same simulated noise.

### Operating conditions

The experiments evaluate:

- Six SNR values.
- Four packet-loss probabilities.
- Two Pi workload conditions.
- Two mission priorities.
- Two receiver-capacity conditions.
- Multiple encoder and latent configurations.

The workload and receiver-capacity categories are configured experimental scenarios, not live measurements of a deployed UAV network.

### Compared policies

The system is compared against:

1. Adaptive controller.
2. Fixed full encoder with k = 64.
3. Fixed small encoder with k = 16.
4. Simple threshold-based policy.
5. Conventional JPEG quality-75 baseline.
6. Label-aware oracle benchmark.

The oracle uses ground-truth labels to select the best action for each image. It is a non-deployable upper bound, not a practical controller.

---

## 8. Evaluation Metrics

The project evaluates the following metrics:

| Metric | Purpose |
|---|---|
| End-to-end accuracy | Measures correctness of the final system output; rejections count as incorrect |
| Selective accuracy | Measures accuracy among accepted predictions |
| Coverage | Fraction of images receiving a final prediction |
| Bits per image | Measures communication cost |
| Expected Calibration Error (ECE) | Measures confidence calibration |
| Median latency | Measures typical inference time |
| p95 latency | Measures tail inference latency |
| Memory usage | Measures receiver resource requirements |
| Estimated energy | Estimates energy using assumed board power and execution latency |
| Oracle gap | Measures the difference between a policy and the label-aware upper bound |

Energy is estimated as:

\[
E = 3.7 \text{ W} \times \text{execution time}
\]

This is an estimate, not a direct power-meter measurement.

---

## 9. Main Experimental Results

### 9.1 Semantic communication versus JPEG

At 10 dB:

| Method | Validation accuracy | Bits per image |
|---|---:|---:|
| Full semantic encoder, k = 16 | 83.9% | 128 |
| JPEG quality 75 | 75.4% | Approximately 7,350 |

Semantic communication achieves higher classification accuracy with substantially fewer transmitted bits.

The full encoder with k = 64 achieves approximately 82–84% accuracy across the evaluated SNR range, using 512 bits per image.

### 9.2 Raspberry Pi performance

The Raspberry Pi 3B+ measurements show that the small encoder substantially reduces edge computation.

| Measurement | Full encoder | Small encoder |
|---|---:|---:|
| Median latency | 25.7 ms | 2.3 ms |
| p95 latency | 100.2 ms | 5.9 ms |

The small encoder reduces median latency by approximately 11 times and p95 latency by approximately 17 times.

This improvement comes at the cost of approximately 19–21 percentage points of classification accuracy.

### 9.3 Generative receiver evaluation

The cVAE receiver did not provide a measurable classification improvement over the plain MLP receiver across the 48 tested conditions.

Increasing the number of receiver samples also did not produce a meaningful improvement.

Consequently, the final controller selects a plain receiver with m = 1.

This is an important negative result: adding a generative model does not automatically improve task-oriented communication.

### 9.4 Confidence calibration

Temperature scaling reduces expected calibration error to below 0.03 for the full encoder in the reported operating conditions.

At 10 dB, full-encoder accepted accuracy increases from:

- 83.3% with no rejection.
- 92.6% at 80% coverage.
- 96.5% at 60% coverage.

Rejecting uncertain predictions improves the reliability of accepted outputs, but reduces coverage.

### 9.5 Adaptive controller performance

Averaged across all 24 SNR, workload, and priority conditions in constrained-capacity mode:

| Policy | End-to-end accuracy | Mean bits per image |
|---|---:|---:|
| Adaptive controller | 68.1% | 2,723 |
| Fixed full/64 | 82.0% | 512 |
| Fixed small/16 | 63.8% | 128 |
| Simple threshold | 66.3% | 3,088 |
| Oracle | 88.6% | 250 |
| JPEG quality 75 | 62.8% | 7,351 |

The adaptive controller does not outperform the fixed full-encoder policy on end-to-end accuracy.

The main reason is its rejection-and-fallback path: rejected semantic predictions are replaced with JPEG predictions that are less accurate and more expensive.

### 9.6 Oracle benchmark

The label-aware oracle reaches 88.6% average end-to-end accuracy using approximately 250 bits per image.

The 20.5 percentage-point gap between the adaptive controller and oracle is decomposed into:

- 13.9 percentage points from the rejection-and-fallback path.
- 6.6 percentage points from per-image routing.

This suggests that improving the rejection policy and introducing better per-image action selection are more promising than simply increasing receiver complexity.

### 9.7 Robustness to packet loss

The adaptive controller's average accuracy changes from 68.1% at zero packet loss to 66.6% at 20% packet loss.

However, mean communication cost increases from 2,723 to 3,666 bits per image because more images require fallback.

At −5 dB, fallback is unavailable under the simulated JPEG channel model, and rejection becomes particularly costly.

---

## 10. Raspberry Pi Deployment and Ground Station

The semantic encoders are exported to ONNX and executed using ONNX Runtime on a Raspberry Pi 3B+.

The implementation includes:

- Encoder profiling.
- Adaptive Pi inference.
- Optional synthetic CPU stress testing.
- HTTP communication between the Raspberry Pi and ground station.
- Ground-side channel simulation.
- Ground-side receiver inference.
- Reliability evaluation and JPEG fallback handling.

The HTTP demonstration exercises the message flow between the two endpoints on a LAN. The wireless channel itself remains simulated.

### Running the ground station

From the repository root:

```bash
python ground_station/server.py
```

### Running the Raspberry Pi client

On the Raspberry Pi:

```bash
python pi_deployment/send_to_ground.py
```

### Profiling the Raspberry Pi encoder

```bash
python pi_deployment/run_pi.py --warmup 10 --runs 100
```

### Running adaptive Pi inference

```bash
python pi_deployment/run_adaptive_pi.py
```

Synthetic CPU stress can optionally be applied using `stress-ng`.

---

## 11. Repository Structure

```text
.
├── configs/
│   └── config.yaml
│
├── dashboard/
│   ├── app.py
│   └── requirements.txt
│
├── docs/
│   ├── Adaptive_Semantic_Communication_Report_v2.pdf
│   ├── Adaptive_Semantic_Communication_Report_IEEE.pdf
│   ├── experiment_contract.md
│   ├── interfaces.md
│   └── receiver_interface.md
│
├── experiments/
│   ├── train_cifar10.py
│   ├── validate_receivers.py
│   ├── ablation_validation.py
│   ├── build_receiver_capacity_table.py
│   ├── compare_policies_validation.py
│   ├── evaluate_adaptive_validation.py
│   ├── plot_day3_validation.py
│   └── run_day3_final_validation.sh
│
├── ground_station/
│   └── server.py
│
├── pi_deployment/
│   ├── prepare_pi.py
│   ├── run_pi.py
│   ├── run_adaptive_pi.py
│   ├── send_to_ground.py
│   └── requirements-pi.txt
│
├── receiver_results_and_code/
│
├── results/
│   ├── experiment_manifest.json
│   ├── policy_comparison_validation_summary.csv
│   ├── risk_coverage_validation.csv
│   └── ...
│
├── src/
│   └── semantic_comm/
│
├── tests/
│   ├── test_core.py
│   └── test_receivers.py
│
├── receiver_models.zip
├── requirements-training.txt
├── Project Plan.md
└── README.md
```

The exact contents of result and artifact directories may vary between repository versions.

---

## 12. Installation and Dependencies

The project uses Python and PyTorch for model training, ONNX for model export, and ONNX Runtime for inference.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the training dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements-training.txt
```

The training requirements file contains PyTorch and TorchVision. The inference and experiment scripts also use NumPy, Pillow, and ONNX Runtime.

Install these additional packages:

```bash
pip install numpy pillow onnx onnxruntime matplotlib
```

For Raspberry Pi deployment, install the packages listed in:

```bash
pip install -r pi_deployment/requirements-pi.txt
```

**Dependency note:** The repository snapshot includes `requirements-training.txt` but does not include a root-level `requirements.txt`. A fully pinned, unified dependency file remains a reproducibility improvement.

---

## 13. Model Checkpoints

Trained model artifacts are distributed separately from the Git-tracked source files in:

```text
receiver_models.zip
```

Restore the archive from the repository root:

```bash
unzip receiver_models.zip
```

The archive contains trained encoder and receiver checkpoints, ONNX exports, receiver metadata, and sample data.

The report's reproduction procedure assumes that the model archive has been restored before running experiments.

---

## 14. Reproducing the Experiments

Run commands from the repository root.

### Step 1: Train the encoders

```bash
python experiments/train_cifar10.py --variant small --epochs 30 --seed 42

python experiments/train_cifar10.py --variant full --epochs 30 --seed 42
```

### Step 2: Validate receiver configurations

```bash
python experiments/validate_receivers.py

python experiments/ablation_validation.py

python experiments/summarize_validation_handoff.py
```

These experiments evaluate latent dimension selection, receiver sample count, calibration, confidence thresholds, and generative receiver ablations.

### Step 3: Run the final validation suite

```bash
bash experiments/run_day3_final_validation.sh
```

The final validation suite includes controller construction, policy comparisons, packet-loss experiments, and the oracle benchmark.

The report identifies the output directory as:

```text
results/day3_validation_final/
```

### Step 4: Run unit tests

```bash
python -m pytest tests/
```

### Step 5: Raspberry Pi profiling

```bash
python pi_deployment/run_pi.py --warmup 10 --runs 100

python pi_deployment/run_adaptive_pi.py
```

### Step 6: Run the Pi-to-ground demonstration

Start the server on the ground machine:

```bash
python ground_station/server.py
```

Then run the client on the Raspberry Pi:

```bash
python pi_deployment/send_to_ground.py
```

**Reproducibility note:** The report describes the intended reproduction procedure. Re-running the complete training and validation pipeline may require restoring the appropriate checkpoints and dependencies. The exploratory test-set outputs must not be used for tuning or presented as the primary validation evidence.

---

## 15. Results and Experiment Files

The repository includes experiment scripts, CSV outputs, model artifacts, and plots.

Important result files include:

- `results/experiment_manifest.json`
- `results/encoder_sweep.csv`
- `results/adaptive_validation_summary.csv`
- `results/policy_comparison_validation_summary.csv`
- `results/risk_coverage_validation.csv`
- `results/reliability_summary_validation.csv`
- `results/pi_profile_pi3b.csv`

The experiment manifest records artifact provenance, including model hashes and configuration information.

The validation-only results are the primary evidence used in the final report.

The exploratory test-set run is retained for provenance and must not be treated as a pristine held-out evaluation.

---

## 16. Limitations

The following limitations are important when interpreting the results:

1. **Dataset:** CIFAR-10 contains small 32 × 32 images and is not representative of the complexity and class imbalance of real aerial imagery.
2. **Simulated wireless channel:** AWGN and Bernoulli packet loss are simulated. No real RF hardware, Rayleigh fading, interference, or UAV mobility is evaluated.
3. **UAV platform:** The Raspberry Pi represents edge computation only. Full flight-control workloads, thermal constraints, and battery dynamics are not modeled.
4. **JPEG approximation:** The fallback uses a hard-threshold block-error model rather than a real LDPC implementation. Forward error correction overhead is excluded.
5. **Energy:** Energy is estimated using assumed 3.7 W board power multiplied by execution time; it is not measured using a power meter.
6. **Receiver hardware:** Receiver profiling was performed on an x86_64 laptop under Ubuntu/WSL2 rather than a dedicated ground-station device.
7. **Oracle benchmark:** The oracle uses ground-truth labels and may ignore Pi workload constraints. It is a non-deployable upper bound.
8. **Agent behavior:** The agents use fixed decision rules. They do not learn online, and the scenario monitor reads configured conditions rather than sensing a live network.
9. **Stress testing:** The Raspberry Pi stress experiment used one repeated image.
10. **Test-set history:** The CIFAR-10 test partition was accessed by exploratory scripts before the final evaluation. The final test-set run also used an earlier controller table. Therefore, validation results are the primary evidence.
11. **Training seeds:** Encoders were trained using a single seed (42). Seed variation was evaluated for receivers and channels, not across independently trained encoder models.

---

## 17. Conclusions and Future Work

The project demonstrates that task-oriented semantic communication can transmit useful classification information with substantially fewer bits than conventional JPEG transmission.

The small encoder provides a significant reduction in Raspberry Pi inference latency, while temperature scaling and selective classification improve the reliability of accepted predictions.

However, the experiments also reveal important negative results:

- The cVAE receiver did not improve classification over the plain MLP receiver.
- Increasing the number of receiver samples did not provide a meaningful benefit.
- The adaptive controller did not outperform the fixed full-encoder policy on end-to-end accuracy.
- The JPEG fallback can reduce performance when it replaces a more accurate semantic prediction.

The oracle benchmark indicates that better per-image routing and a more effective rejection policy could substantially improve the system.

Future work includes:

1. Implementing incremental semantic transmission, such as sending additional latent dimensions or escalating to the full encoder.
2. Learning a per-image routing policy that approaches the oracle benchmark.
3. Selecting confidence thresholds using end-to-end utility.
4. Disabling rejection when no usable fallback is available.
5. Implementing real LDPC coding and evaluating Rayleigh fading.
6. Measuring energy using a physical power meter.
7. Running receiver inference on dedicated ground-station hardware.
8. Evaluating larger aerial-imagery datasets.

---

## 18. Team Contributions

**Abishek Thirunavukkarasu**

- Raspberry Pi deployment and profiling.
- Channel simulation.
- Controller and lookup-table implementation.
- JPEG baseline.
- Experiment harness.
- System-level evaluation and oracle benchmark.
- Raspberry Pi-to-ground-station demonstration.
- Agent integration.

**Sanjay Kumar Palanivelu**

- Encoder and receiver training.
- Plain, wide, and cVAE receiver implementations.
- Learned non-generative baseline.
- Calibration and confidence-threshold recommendations.
- Validation-only receiver handoff.

**Shared contributions**

- Configuration.
- Interface contract.
- System integration.
- Final report.

---

## 19. Final Project Report

The complete technical report is available in:

```text
docs/Adaptive_Semantic_Communication_Report_v2.pdf
```

An IEEE-formatted version is also included:

```text
docs/Adaptive_Semantic_Communication_Report_IEEE.pdf
```

The report contains the complete mathematical formulation, implementation details, experimental methodology, result tables, analysis, references, reproduction instructions, and project contributions.


## 12. Installation and Dependencies

The project uses Python, PyTorch, TorchVision, ONNX, and ONNX Runtime for model training, export, and inference.

### Research and Development Environment

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the complete research and experiment dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Training-Only Environment

For a minimal environment dedicated to encoder training:

```bash
pip install -r requirements-training.txt
```

### Raspberry Pi Deployment

Install the lightweight inference dependencies on the Raspberry Pi:

```bash
pip install -r pi_deployment/requirements-pi.txt
```

### Dashboard

Install the dashboard dependencies:

```bash
pip install -r dashboard/requirements.txt
```

### Run Tests

From the repository root:

```bash
pytest -q
```

**Dependency note:** The full research environment includes the dependencies used for experiment execution, result processing, model export, inference, and testing. The Raspberry Pi and dashboard environments are maintained separately to avoid unnecessary installations.





**Important:** This is a practical dependency specification, not a fully tested, version-locked environment. For reproducibility, test it in a fresh virtual environment before claiming clean-install support.

---

**University of Massachusetts Amherst**  
**Department of Electrical and Computer Engineering**  
**ECE 527/627 — December 2026**
