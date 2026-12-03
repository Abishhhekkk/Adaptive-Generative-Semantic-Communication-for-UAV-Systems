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

## 5. Timeline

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

### Day 3: Joint Adaptive-System Experiments

**Goal:** Evaluate the coupled decisions in the pitch: what the Raspberry Pi computes locally, how much task-relevant information it sends, and how much inference the ground receiver performs.

**System roles and experiment inputs**

- The Pi/UAV side runs the selected encoder **E** and chooses the transmitted semantic dimension budget **k**. It sends task-relevant latent information, not a reconstructed image.
- The ground station runs the selected receiver and uses compute budget **m** to produce class probabilities and confidence. The controller applies the priority-dependent confidence threshold **τ** to accept, request more information when supported, or use the safe reject/fallback path.
- Build scenario rows from channel quality (SNR and packet loss; Rayleigh only if implemented), measured Pi load, mission priority (accuracy or latency), and ground-receiver capacity. Use measured receiver costs where available. If receiver capacity is only represented by configured normal/constrained modes, label it as a simulation setting rather than a live measurement.
- The current controller is a validation-derived lookup table. Unless live sensing is actually added and tested, provide scenario conditions as inputs and describe the result as scenario-based adaptation, not real-time wireless sensing. The UAV-to-ground channel remains simulated.

**Experiments**

1. Revalidate Sanjay's updated encoder and receiver artifacts. Record model versions, configuration, split, and seeds before generating results.
2. Run validation sweeps for both encoder variants over **k = 16, 32, 48, 64** and every configured SNR. Preserve 8-bit quantization and fixed total transmit power. Report accuracy and bits per image; determine whether each increase in k earns its extra bits, including at low SNR.
3. Measure receiver accuracy versus **m = 1, 2, 4, 8** for the plain and generative receivers at representative SNRs. Include receiver parameter/inference cost and calibrated confidence. Use Sanjay's calibration/tau recommendations as candidates, then select τ on validation only. If the generative receiver or larger m has no measured benefit, report that honestly and choose the lower-cost validated option.
4. Build the controller table from validation data. Map channel quality, Pi load, mission priority, and receiver capacity to **(E, k, receiver choice, m, τ)**. The Pi-side E/k choices and ground-side receiver/m choices must be visible separately in the output.
5. Compare at matched transmitted-bit budgets and identical data/channel conditions:
   - The adaptive joint policy.
   - Conventional compression and transmission (JPEG + LDPC if working; otherwise JPEG with the documented threshold block-error approximation).
   - The task-oriented learned non-generative semantic baseline.
   - Fixed transmission and computation budgets.
6. Compare the adaptive controller with fixed settings, a simple threshold policy, and an oracle reference. Label the oracle as a validation-derived upper bound, not a deployable policy.
7. Tune **k, m, τ**, and all policy settings on validation data only. Freeze the configuration and evaluate the test set once.
8. Report reliability: accuracy without rejection, accuracy at 80% and 60% acceptance, ECE, and risk-coverage curves. Also report accuracy, transmitted bits, end-to-end latency, Pi computation, and receiver computation.
9. Complete ablations: no controller; no generative prior; fixed encoder (no local-compute adaptation); and fixed receiver compute budget. Preserve the existing rejection/fallback behavior and clearly identify the JPEG channel approximation wherever used.
10. Save run configuration, model/version identifiers, per-image or aggregate CSVs, and plots so every comparison can be traced.

**End-of-day milestone:** Results show how the joint policy changes Pi-side computation and transmitted semantic information, and ground-side inference effort, across the tested scenarios. Primary CSVs and plots are complete, with assumptions and unsupported live behavior clearly labeled.

### Day 4: Buffer, Verification, and Write-up

- Fix remaining issues and regenerate affected plots from the frozen configurations. Do not retune using test-set results.
- Verify data splits, seeds, model versions, fixed-power and matched-bit accounting, calibration, controller selections, and all reported metrics. Check that the test set was evaluated only once.
- Reconcile the report and figures with the pitch architecture: resource-constrained Pi, adaptive controller, simulated UAV-to-ground wireless channel, powerful ground receiver, and reliable mission output.
- Write the report by ownership:
  - **Abishek:** system architecture and controller, Raspberry Pi deployment/profiling, channel and stated channel assumptions, compression/non-generative/fixed-policy baselines, and system evaluation.
  - **Sanjay:** encoder and receiver training, receiver architecture, generative model, confidence calibration, receiver cost, and receiver/generative ablations.
  - **Together:** interface/integration, fair comparisons, conclusions, and final review.
- State conclusions from measured evidence. In particular, do not claim a generative-receiver or adaptive-m benefit if the ablations do not show one; explain what simpler validated choice is used.
- Include limitations:
  - CIFAR-10 is the initial classification task.
  - The UAV-to-ground wireless channel is evaluated in simulation; there is no real RF transmission.
  - No physical UAV dynamics are modeled.
  - Raspberry Pi measurements represent edge computation, not a complete UAV deployment.
  - JPEG with a hard-threshold block-error model is an approximation, not LDPC; identify it wherever used.
  - Any CPU-time × assumed-power energy value is an estimate, not a direct power measurement.
- Produce the final report, verified CSVs, and plots, and record exact commands/configuration needed to reproduce them.
## 6. Metrics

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

## 7. Quality Checklist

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

## 8. Known Risks

- **Generative part may not beat a plain decoder:** Time-box to approximately six hours on Day 2. If there is no measurable improvement, report the ablation honestly and reframe the contribution around the controller, Pi measurements, and rejection mechanism.
- **Local compute adaptation requires two real encoder variants:** Decide both architectures on Day 1. Late changes invalidate Pi profiling.
- **Energy measurement on the Pi:** No built-in energy sensor. Decide the measurement method on Day 1.
- **LDPC is a time sink:** Fall back to the documented block-error model if necessary.
- **Fair bit-budget accounting:** Define once on Day 1 and apply consistently to every method.
- **Architecture changes after Day 1:** Not allowed without repeating affected Pi profiling and experiments.
- **Power normalization:** Keep total transmission power consistent across k values.

## 9. If Behind, Cut in This Order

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
