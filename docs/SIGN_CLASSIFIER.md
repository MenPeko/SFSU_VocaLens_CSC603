# Sign classifier

The local sign classifier is a softmax regression (multinomial logistic regression) over 344 hand-built features per clip. It has 2,760 parameters, trains in seconds on a CPU in plain Python, and predicts in under a millisecond. A confidence gate decides whether its answer is spoken or the sign is sent to Gemini.

Code: `sign_classifier_service/classifier.py` (features, inference, gate), `sign_classifier_service/train.py` (training), and `sign_classifier_service/app.py` (FastAPI service). The browser-side extractor is in `src/webview/hooks/useSignLanguage.ts`.

## Pipeline

1. **Landmarks.** MediaPipe Holistic (`@mediapipe/holistic` 0.5.1675471629) runs in the browser. Each frame gives 21 points per hand, 7 upper-body pose joints, and lip and eye points.
2. **Normalization.** Every point is centered on the midpoint between the shoulders and divided by the shoulder width:

   ```math
   p' = \frac{p - c}{s}, \qquad c = \tfrac{1}{2}(p_{\text{L shoulder}} + p_{\text{R shoulder}}), \quad s = \lVert p_{\text{L shoulder}} - p_{\text{R shoulder}} \rVert
   ```

   This removes most of the effect of where the signer sits and how far they are from the camera.
3. **Window.** The browser keeps a rolling window of up to 48 frames, about 2 seconds at 24 fps. It sends the window when the hands go down. Sequences shorter than 6 frames are rejected.
4. **Extractor stamp.** Every sequence carries an extractor version (`src/sign/extractor-version.ts`, currently `mediapipe-holistic-js@0.5.1675471629+schema-v2`). A model only accepts sequences with the stamp it was trained on. Otherwise it returns `no_sign` with reason `extractor_mismatch`, so training data and live data can't silently drift apart.
5. **Features.** The sequence is resampled to 24 frames and turned into 344 numbers (below).
6. **Model and gate.** The softmax scores the eight signs, and the gate decides whether to trust the top score.

## Features

The sequence is resampled to exactly 24 frames by nearest index. For a clip of T frames, output frame k takes input frame:

```math
i_k = \operatorname{round}\!\left( \frac{k\,(T-1)}{23} \right), \qquad k = 0, \dots, 23
```

Each frame gives 14 numbers, and the whole clip gives 8 more, so 24 × 14 + 8 = 344.

| Group | Features | How it is computed |
| --- | --- | --- |
| Per frame, each hand (8) | Visible (0 or 1) | Whether MediaPipe found the hand |
| | Fingers extended (0–1) | Share of the 5 fingers whose tip is more than 1.2× farther from the wrist than its base joint |
| | Openness (0–1) | Mean tip-to-wrist ÷ base-to-wrist distance ratio r, mapped as (r − 1) / 0.6 and clipped |
| | Palm facing | A score from the palm's normal: the cross product of wrist → index knuckle and wrist → pinky knuckle |
| Per frame, body (6) | Left and right wrist (x, y) | Normalized coordinates |
| | Mouth open | Lip gap relative to mouth width |
| | Arm length | Left plus right shoulder-to-elbow distance |
| Whole clip (8) | Hand presence | Mean number of visible hands ÷ 2 |
| | Wrist motion, left and right | Mean frame-to-frame distance moved by each wrist |
| | Wrist to mouth, left and right | Mean distance from each wrist to the lip center |
| | Openness, left and right | Mean openness over the clip |
| | Mouth open | Mean over the clip |

## Model

Each feature is standardized with the training set's mean and standard deviation:

```math
x_j = \frac{v_j - \mu_j}{\sigma_j}
```

Each sign c gets one linear score (logit) from a weight vector and a bias, initialized to zero:

```math
z_c = b_c + \mathbf{w}_c \cdot \mathbf{x}, \qquad c \in \{\text{wait}, \text{help}, \text{yes}, \text{no}, \text{stop}, \text{again}, \text{thank\_you}, \text{please}\}
```

Softmax turns the scores into probabilities. Subtracting the largest score first keeps the exponentials from overflowing:

```math
P(c \mid \mathbf{x}) = \frac{e^{\,z_c - \max_k z_k}}{\sum_{k=1}^{8} e^{\,z_k - \max_k z_k}}
```

That is 8 × 344 weights plus 8 biases, so 2,760 parameters.

## Training

**Class weights** make rare signs count as much as common ones. N is the number of training clips, K = 8 signs, and n_c is the number of clips of sign c:

```math
\alpha_c = \frac{N}{K \, n_c}
```

**Loss:** class-weighted cross-entropy, normalized by the total weight A, plus L2 weight decay (λ = 0.0005):

```math
\mathcal{L} = -\frac{1}{A} \sum_{i=1}^{N} \alpha_{y_i} \log P(y_i \mid \mathbf{x}_i) \; + \; \frac{\lambda}{2} \sum_{c} \lVert \mathbf{w}_c \rVert^2, \qquad A = \sum_{i=1}^{N} \alpha_{y_i}
```

**Gradients.** For each clip, the error for sign c is its predicted probability minus 1 if c is the true sign, or minus 0 otherwise. The bias gets no weight decay:

```math
\frac{\partial \mathcal{L}}{\partial \mathbf{w}_c} = \frac{1}{A} \sum_{i} \alpha_{y_i} \big( P(c \mid \mathbf{x}_i) - [y_i = c] \big)\, \mathbf{x}_i + \lambda \mathbf{w}_c, \qquad
\frac{\partial \mathcal{L}}{\partial b_c} = \frac{1}{A} \sum_{i} \alpha_{y_i} \big( P(c \mid \mathbf{x}_i) - [y_i = c] \big)
```

**Updates.** Full-batch gradient descent: every training clip goes into every step. The learning rate decays 4% per epoch:

```math
\mathbf{w}_c \leftarrow \mathbf{w}_c - \eta_t \frac{\partial \mathcal{L}}{\partial \mathbf{w}_c}, \qquad \eta_t = 0.12 \times 0.96^{\,t}
```

**Early stopping.** When validation clips are available, the unweighted cross-entropy on them is computed after each epoch. Training stops after 20 epochs without an improvement of at least 0.0001, and the best epoch's weights are kept.

| Setting | Value | Flag on `sign_classifier_service.train` |
| --- | --- | --- |
| Max epochs | 180 | `--epochs` |
| Starting learning rate | 0.12, × 0.96 per epoch | `--learning-rate` |
| Weight decay (λ) | 0.0005 | `--weight-decay` |
| Early stopping | patience 20, min improvement 0.0001 (evaluation harness) | `eval/config.json` |
| Validation split | 20% per label | `--validation-ratio` |
| Seed | 42 | `--seed` |

The trainer's own validation split takes random clips from the same recordings, so its accuracy is optimistic. Held-out numbers come only from the evaluation harness, described under Evaluation below.

## Inference and the confidence gate

The predicted sign is the one with the highest probability. Let p₁ and p₂ be the two highest probabilities:

```math
\hat{y} = \arg\max_c P(c \mid \mathbf{x}), \qquad
\text{status} = \begin{cases}
\text{recognized} & p_1 \ge 0.80 \ \text{and}\ p_1 - p_2 \ge 0.15 \\
\text{uncertain} & p_1 \ge 0.40 \\
\text{no\_sign} & \text{otherwise}
\end{cases}
```

`src/services/sign-translation-resolver.ts` acts on the status:

- **recognized:** the app speaks the sign's fixed English phrase (`CORE_SIGN_CANONICAL_TEXT` in `src/sign/core-signs.ts`), with no Gemini call.
- **uncertain, no_sign, or no classifier:** Gemini reads a grid of the sign's frames. Fingerpose handshape hints go along, marked as noisy. It returns English, or `NO_SIGN_FOUND`.

Each model file stores its thresholds. On ASL Citizen's held-out signers, raising the confidence bar trades coverage for accuracy:

| Confidence bar (lead ≥ 0.15) | Signs the classifier answers itself | Accuracy of those answers |
| --- | ---: | ---: |
| 0.40 | 82.9% | 82.3% |
| 0.60 | 68.3% | 91.1% |
| **0.80 (default)** | **40.2%** | **90.9%** |
| 0.95 | 12.2% | 100.0% |

## Model file format

`bun run sign:train-model` writes `data/sign-models/core-sign-<timestamp>.json` and points `data/sign-models/active-model.json` at it. The service reloads the model on the next request.

| Key | Contents |
| --- | --- |
| `modelFamily` | `temporal-landmark-softmax-v1` |
| `modelVersion`, `trainingRunId`, `trainedAt` | Identifiers and timestamp |
| `extractor` | The extractor stamp the model accepts |
| `labels` | The eight sign labels, in weight-row order |
| `featureMean`, `featureStd` | Standardization statistics, 344 each |
| `weights`, `bias` | 8 × 344 weights and 8 biases |
| `thresholds` | `recognizedConfidence` 0.80, `recognizedMargin` 0.15, `uncertainFloor` 0.40 |
| `dataset`, `metrics` | Clip counts per label, training and validation accuracy, confusion matrices |

## Evaluation

The full method is in [SIGN_EVAL_PLAN.md](SIGN_EVAL_PLAN.md). In short:

- **Held-out test sets.** Our own recordings from separate sessions, and ASL Citizen's official test signers, who never appear in training.
- **Leak checks run before training and abort the run on failure.** They check source-video IDs, landmark hashes, near-duplicate distance, and signer and session overlap.
- **Metrics.** Accuracy, macro-F1, per-sign precision and recall, confusion matrices, gate coverage, false accepts and latency.
- **Intervals.** 95% bootstrap intervals from 1,000 resamples (seed 42) of whole test groups, so clips from one signer are resampled together.
- **Keep rule.** A new dataset stays only if accuracy on our own held-out recordings goes up.

### Results

From [SIGN_RESULTS.md](SIGN_RESULTS.md), runs of 2026-11-15:

| Training data | Clips | Our held-out (n = 164) | ASL Citizen test signers (n = 78) | Decision |
| --- | ---: | --- | --- | --- |
| Our recordings only | 160 | 59.2% (51.8–66.5) | 43.6% (33.3–53.8) | baseline |
| + ASL Citizen | 301 | 81.1% (75.0–86.6) | 74.4% (62.8–83.3) | kept |

From [reports/baseline-evaluation.md](../reports/baseline-evaluation.md), 2026-11-17. This uses the ASL Citizen signer-disjoint split, 82 test clips from 10 held-out signers:

| Classifier | Top-1 accuracy | Macro-F1 | Accuracy of gated answers | False accepts | Latency p50 |
| --- | --- | --- | ---: | ---: | ---: |
| Softmax regression | 76.8% (68.3–85.2) | 0.757 (0.657–0.844) | 90.9% | 3.7% | 0.6 ms |
| Cosine nearest neighbors (previous model) | 69.5% (61.6–76.6) | 0.671 (0.583–0.746) | none accepted | 0.0% | 6.3 ms |

### Why softmax regression

The previous nearest-neighbor model scored every clip at 0.97–0.99 confidence, with a median gap of 0.0024 to the runner-up. The gate therefore could never accept anything. The softmax gives probabilities that spread out, so the gate can separate easy clips from hard ones. It also beats nearest neighbors on accuracy.

A sequence model (GRU, temporal CNN or transformer over landmark frames) could learn timing and motion on its own. With a few hundred clips it would overfit. [RECOMMENDED_ADDITIONS.md](RECOMMENDED_ADDITIONS.md) says when to switch.

### Not measured yet

- **The model in the app.** The promoted model has no held-out score yet. Its recorded validation accuracy uses the trainer's random split.
- **Non-signs.** There are no "not a sign" clips, so the false-alarm rate on ordinary movement is unknown.
- **Calibration.** Confidences are raw softmax probabilities and are not calibrated.
- **Known weak spot.** On ASL Citizen's test signers, 6 of 10 *thank you* clips were read as *please*.
