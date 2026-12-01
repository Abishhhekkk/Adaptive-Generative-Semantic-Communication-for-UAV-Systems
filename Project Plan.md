# Project Plan: Adaptive Generative Semantic Communication

**Course:** ECE 527/627 — UMass Amherst  
**Team:** Abishek Thirunavukkarasu and Sanjay Kumar Palanivelu  
**Target:** Complete in 3–4 days

---

## 1. Definitions

Use these definitions consistently in code, experiments, and the final report.

- **k:** Number of transmitted latent dimensions (communication budget).
- **m:** Number of latent samples the receiver draws and averages (receiver compute budget).
- **τ (tau):** Confidence acceptance threshold, set per priority class.
- **E:** Encoder variant running on the Raspberry Pi (small or full CNN; local compute budget).
- **Aggregation rule:** Average class probabilities over the m samples, then calculate confidence as the maximum class probability of the averaged prediction.
- **Primary task:** CIFAR-10 classification. Semantic communication means transmitting class-relevant information, not preserving pixel fidelity.
- **Power constraint:** Maintain the same total transmission power across different k values.

No image reconstruction metrics (PSNR/SSIM) are required.

## 2. The Three Coupled Decisions

The controller must adapt all three resources.

### 2.1 Local computation (E)

- High Pi load selects the small encoder.
- Low Pi load allows the full encoder.
- Both encoder variants must produce compatible latent representations with the same maximum dimension.
- The two architectures must have genuinely different computational costs.

### 2.2 Transmitted representation size (k)

- Select k through validation sweeps.
- Candidate values: 16, 32, 48, 64.
- More dimensions are not automatically better at low SNR because power per dimension decreases under a fixed total power constraint.
- Validation determines the appropriate k for each operating condition.

### 2.3 Receiver computation and reliability (m, τ)

- Increase m only where accuracy-versus-m experiments demonstrate a benefit.
- Average class probabilities across m receiver samples.
- Accept predictions when confidence exceeds the priority-dependent threshold.
- Otherwise request more dimensions if supported, or reject and use the safe fallback.

## 3. Team and Machines

| Person | Machine | Responsibilities |
|---|---|---|
| Abishek | Raspberry Pi + laptop (integration machine) | Pi encoder deployment and profiling, channel, controller, JPEG+LDPC baseline, experiment harness, metrics and plots |
| Sanjay | Own laptop | Encoder and receiver training, plain decoder, conditional VAE, task-oriented learned non-generative baseline, confidence calibration |

**Shared responsibilities:** Configuration, interface contract, integration, experimental fairness, and final report.

## 4. Handoffs

| From | To | Deliverable | Deadline |
|---|---|---|---|
| Both | Both | Repository, config, pinned requirements, interface contract | Day 1 |
| Sanjay | Abishek | Placeholder encoder checkpoints for both variants | Day 1 |
| Sanjay | Abishek | Final encoder and receiver checkpoints | Day 2 |
| Abishek | Sanjay | Pi latency and energy table for both encoder variants | Day 2 |
| Sanjay | Abishek | Calibration results and ablation CSV | Day 2 |

Checkpoints should be shared through Drive or GitHub Releases, not committed to Git.

## 5. Working Rules

1. One repository and one configuration file. No private copies of model definitions.
2. Both encoder architectures (small and full) are frozen on Day 1. Weights may change, but layers cannot.
3. Both encoders must output the same maximum latent dimension.
4. Pin the same PyTorch version on both laptops, compatible with the Raspberry Pi.
5. Export encoders using ONNX or TorchScript early.
6. Use identical data splits and random seeds from the shared configuration.
7. Name checkpoints by version, encoder variant, and k (e.g., `encoder_full_k32_v1.pt`).
8. Work on personal branches and merge into `main` through pull requests.
9. Commit small result CSVs so both team members plot from identical data.
10. **Fairness rule:** The cVAE and plain-decoder receivers must use the same encoder features, solve the same classification task, and be evaluated under identical channel conditions and bit budgets. Report receiver parameter counts and keep them roughly matched.
11. **Baseline naming:** The jointly trained encoder and plain decoder is the task-oriented learned non-generative baseline. Do not call it DeepJSCC unless a proper DeepJSCC implementation is added.

## 6. Timeline

### Day 1: Setup and Contracts

**Together (first 2 hours):**

- Freeze interfaces: encoder, channel, receiver, controller, and metrics.
- Freeze both encoder variants (small and full).
- Ensure both variants have compatible latent dimensions.
- Fix bits-per-image accounting: k × bits per dimension, using 8-bit quantization.
- Fix total transmission power and normalization.
- Fix SNR grid, random seeds, and train/validation/test split.
- Finalize the shared configuration file.

**Abishek:**

- Deploy both encoder variants on the Raspberry Pi using placeholder weights.
- Take initial latency measurements for each encoder.
- Decide the energy measurement method (USB power meter or CPU time × measured power).
- Build the channel module (AWGN and packet loss).
- Implement a dummy end-to-end run.

**Sanjay:**

- Train baseline encoder(s) and plain decoder.
- Establish the task-oriented learned non-generative baseline.

**End-of-day milestone:** One CIFAR-10 image flows through the entire pipeline and produces a logged metrics row.

### Day 2: Real Components and Key Ablations

**Sanjay:**

- Train the conditional VAE receiver.
- Run the cVAE versus plain-decoder ablation early.
- Measure classification accuracy versus m at several SNRs.
- Calibrate prediction confidence.
- Report receiver parameter counts.

**Abishek:**

- Profile both encoder variants on the Pi over many runs.
- Measure median and p95 latency, excluding warm-up.
- Repeat profiling under CPU stress.
- Record CPU utilization, memory usage, and energy per inference where feasible.
- Build the controller lookup table: (E, k, m, τ).
- Ground Pi-load decisions in actual measurements.
- Implement the reject/fallback path.
- Build the JPEG+LDPC baseline.
- If LDPC is not working by midday, use JPEG plus a threshold-based block-error model and explicitly document the approximation.

**End-of-day milestone:** cVAE versus plain-decoder ablation results are available. Decide whether the generative receiver helps everywhere, only at low SNR, or provides no measurable improvement.

### Day 3: Experiments

- Run validation sweeps over k at each SNR.
- Determine when additional dimensions actually improve classification.
- Construct the controller lookup table using validation results.
- Run SNR sweeps and matched-bit comparisons:
  - Adaptive system.
  - JPEG+LDPC.
  - Task-oriented learned non-generative baseline.
  - Fixed transmission and computation strategies.
- Compare the controller against:
  - Fixed settings.
  - Simple threshold-based policy.
  - Oracle reference.
- Tune k, m, and τ using validation data only.
- Evaluate the test set once after finalizing configurations.
- Run reliability experiments:
  - Accuracy without rejection.
  - Accuracy at 80% acceptance.
  - Accuracy at 60% acceptance.
  - Expected Calibration Error (ECE).
  - Risk-coverage curve.
- Run remaining ablations:
  - No controller.
  - No generative prior.
  - No local-compute adaptation (fixed encoder).

**End-of-day milestone:** Primary experiment results, CSVs, and plots are complete.

### Day 4: Buffer and Write-up

- Fix remaining issues and regenerate plots.
- Verify all experiment configurations and results.
- Write the report, divided by ownership:
  - **Abishek:** System architecture, Raspberry Pi deployment, channel, controller, baselines, and system evaluation.
  - **Sanjay:** Receiver architecture, training, generative model, calibration, and ablations.
- Add a limitations section:
  - CIFAR-10 is the initial classification task.
  - Wireless channel is simulated.
  - No real RF communication.
  - No physical UAV dynamics.
  - Raspberry Pi measurements represent edge computation, not a complete UAV deployment.

## 7. Metrics

### Primary Metrics

| Metric | Purpose |
|---|---|
| Classification accuracy | Semantic task performance |
| Bits per image | Communication efficiency |
| End-to-end latency | System responsiveness |
| Pi encoder latency | Edge computation cost |
| Pi energy per inference | Edge energy cost |
| Receiver inference cost | Ground-station computation |

### Secondary Metrics

| Metric | Purpose |
|---|---|
| Expected Calibration Error (ECE) | Confidence calibration |
| Risk-coverage curve | Reliability under rejection |
| Accuracy at fixed acceptance rates | Prediction reliability |

## 8. Quality Checklist

Minimum requirements for a defensible project:

1. cVAE versus plain-decoder ablation, with parameter counts reported and roughly matched.
2. Matched-bit comparison using quantized latents and multiple seeds (mean ± standard deviation).
3. Controller compared against fixed, threshold, and oracle references.
4. All three resources adapted: E, k, and m/τ.
5. Ablations demonstrating the contribution of each adaptive resource.
6. Pi latency distribution (median and p95), excluding warm-up, with energy measurement method documented.
7. Receiver inference cost reported for different m values.
8. Rejection shown to improve accuracy on accepted samples using risk-coverage and 80%/60% acceptance results.
9. Validation used for tuning; test set evaluated once.
10. Limitations paragraph included in the final report.

## 9. Known Risks

- **Generative part may not beat a plain decoder:** Time-box to approximately six hours on Day 2. If there is no measurable improvement, report the ablation honestly and reframe the contribution around the controller, Pi measurements, and rejection mechanism.
- **Local compute adaptation requires two real encoder variants:** Decide both architectures on Day 1. Late changes invalidate Pi profiling.
- **Energy measurement on the Pi:** No built-in energy sensor. Decide the measurement method on Day 1.
- **LDPC is a time sink:** Fall back to the documented block-error model if necessary.
- **Fair bit-budget accounting:** Define once on Day 1 and apply consistently to every method.
- **Architecture changes after Day 1:** Not allowed without repeating affected Pi profiling and experiments.
- **Power normalization:** Keep total transmission power consistent across k values.

## 10. If Behind, Cut in This Order

1. True DeepJSCC (not required by the original proposal).
2. Rayleigh fading (keep AWGN and packet loss).
3. Request-more-dimensions path (use reject/fallback directly).
4. Bit-budget sweep (retain the SNR sweep).

**Keep until the end:**

- Adaptive versus fixed comparison.
- No-controller ablation.
- cVAE versus plain-decoder ablation.
- Evidence that local encoder selection reduces actual Pi computation.

---

## Final Research Objective

Demonstrate that jointly adapting edge computation (E), transmitted latent dimensions (k), and receiver inference effort (m), with confidence-based rejection (τ), can improve CIFAR-10 classification performance under communication and computational constraints.

The contribution should be evaluated through matched-bit comparisons, controller baselines, receiver ablations, and real Raspberry Pi profiling.
