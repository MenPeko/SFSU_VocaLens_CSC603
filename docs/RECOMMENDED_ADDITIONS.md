# Recommended additions

The biggest win available now is training the live sign model with ASL Citizen. The held-out experiments already show it lifts accuracy on our own clips from 59% to 81%, but the model the app currently runs was trained on our local captures only. After that, the most valuable work is evidence: held-out and "not a sign" recordings, and graded results for the visual answers.

| Priority | Addition | Why | Effort |
| --- | --- | --- | --- |
| 1 | Train the live model with ASL Citizen | +22 points on our held-out clips in the 2026-11-15 runs | Low: the pipeline exists |
| 2 | Record held-out sessions and "not a sign" clips | No held-out score for the live model; false-alarm rate unknown | Low |
| 3 | Rebalance the training set | *wait* and *thank you* are 307 of the live model's 411 clips | Low |
| 4 | Run the Written Text evaluations | Visual answers and transcription have no graded results | Medium: hand grading |
| 5 | Calibrate confidences, then retune the gate | The 0.80 / 0.15 gate sits on raw probabilities | Low |
| 6 | Mirror augmentation for left-handed signers | Our clips are almost all right-hand led | Low |
| 7 | Grow the vocabulary from ASL Citizen | 8 signs is far from useful conversation | Medium |
| 8 | A sequence model | Learns timing and motion once there is enough data | High |
| 9 | Accessibility pass and user testing | Not yet tested with screen-reader users or Deaf signers | Medium |
| 10 | A local-only privacy mode | Frames and audio currently go to Google and OpenAI | Medium |

## Data

### Train the live model with ASL Citizen

[ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Desai et al., NeurIPS 2023) is a crowdsourced, consented dataset of 83,399 videos of 2,731 isolated ASL signs from 52 Deaf and hard-of-hearing signers.

The evaluation harness already uses it:

- **The tooling exists.** `eval/asl_citizen.py` maps glosses to our eight labels, and `scripts/sign-extract/` runs the same MediaPipe extractor as the app in headless Chromium.
- **It met the keep rule.** In the `plus-asl-citizen` run, own held-out accuracy rose from 59.2% to 81.1%, and accuracy on ASL Citizen's test signers rose from 43.6% to 74.4%.

The promoted app model (`core-sign-20261118T135208Z`) was trained on local captures only. To ship the improvement:

1. Download ASL Citizen (42.8 GB) under its license and unpack it into `data/asl-citizen/`.
2. Filter and extract the clips. Follow the commands in [sign_classifier_service/README.md](../sign_classifier_service/README.md#held-out-evaluation-baseline-vs-public-data).
3. Train with both sources, then score the result on our own held-out sessions with `bun run sign:eval-run`.
4. Promote the new model by pointing `data/sign-models/active-model.json` at it.

**License.** The Microsoft Research license allows non-commercial research use only. It forbids redistributing the data or modifications of it, so the clips, extracted landmarks and trained weights stay out of this repository. See [DATA_LICENSES.md](DATA_LICENSES.md), and cite the paper wherever the dataset is named.

### Record held-out and "not a sign" clips

On the development machine, the registered evaluation sessions held no clips as of the 2026-11-17 dataset audit. Recording them, following [RECORDING_CHECKLIST.md](RECORDING_CHECKLIST.md), gives the live model its first held-out score on our own camera.

Separately, record clips of ordinary movement: scratching, waving, reaching for a cup. Today every test clip is a real sign, so a "false accept" can only mean the wrong sign. There are two ways to use non-sign clips:

- Add a ninth `none` class.
- Measure how often the gate lets a non-sign through, and raise the thresholds until that rate is acceptable.

### Rebalance

The live model's training set has 139 *wait* and 168 *thank you* clips, but only 16–19 of each other sign. Class weighting offsets some of this. It cannot make up for the missing variety in the rare classes. Record until each sign has a similar count, or cap the common ones.

### Mirror augmentation for left-handed signers

The dataset audit found our *wait*, *yes* and *thank you* clips were right-hand led 100% of the time, against 59–74% in ASL Citizen. A cheap fix is to add a mirrored copy of each training clip: negate the normalized x coordinate and swap the left and right hands. Keep it only if it passes the keep rule on held-out clips.

### Grow the vocabulary

ASL Citizen covers 2,731 signs. Adding glosses to `eval/gloss_map.json` and the label list scales the same pipeline. Expect top-1 accuracy to fall as classes are added. Show the top three candidates (the API already returns them), and let Gemini handle anything outside the vocabulary.

Other datasets, such as MS-ASL, can be added one at a time under the same checks: isolated-sign video, a gloss mapping, signer IDs, a duplicate check, and the keep rule. Check each dataset's license and consent terms first. Some public sign datasets were scraped from YouTube without the signers' consent.

## Model

### Calibrate, then retune the gate

Softmax probabilities from a small linear model are usually over- or under-confident. Fit one temperature parameter T on the validation clips, minimizing cross-entropy:

```math
P_T(c \mid \mathbf{x}) = \frac{e^{z_c / T}}{\sum_k e^{z_k / T}}
```

Then check a reliability diagram and re-run the threshold sweep in `eval/baseline.py`. Choose the gate from the measured false-accept rate, not from a fixed 0.80.

### A sequence model, when the data supports it

Once there are a few thousand training clips, try a model that reads the frame sequence directly:

- A one-layer GRU, or a small temporal convolution over the 24 × 14 per-frame features.
- Better, the raw normalized landmarks per frame.

Keep the softmax as the baseline. Use the same harness, leak checks and keep rule. Report model size and CPU latency next to accuracy, since the softmax answers in 0.6 ms.

## Written Text evaluation

The proposal targets have tooling but no results yet:

| Target | Tool | What is needed |
| --- | --- | --- |
| At least 60% correct on 200 VizWiz validation questions, and "unclear" on at least 50% of unanswerable ones | `scripts/vocalens/vizwiz-summary.ts` | Run the questions, then grade the answers by hand |
| Word error rate of 10% or lower on 100 recorded questions | `scripts/vocalens/wer.ts` | Record the questions with reference transcripts |
| Median 5 s and 90th percentile 8 s to the spoken answer | `data/vocalens/timings.jsonl` (written by the app) | A summary script and a fixed test protocol |

VizWiz images stay local under `data/vizwiz/`. Score a prompt change only on the validation split, and only once.

## Accessibility

- Walk the Written Text flow with VoiceOver (macOS and iOS) and TalkBack, and check it against WCAG 2.2 AA.
- The Written Text button says "phone camera" but opens the default camera, usually the laptop's. Fix the label.
- Run usability sessions with screen-reader users and with Deaf signers. Sign-language technology should be designed and judged with the people who use the language.

## Privacy

- **Local transcription.** Offer a mode with no OpenAI calls. `faster-whisper` is already wired in as the last fallback.
- **Local visual answers.** Add an option to answer with a local vision-language model, so camera frames never leave the device.
- **Show where data goes.** Display which provider handled each request in the UI.

## Engineering

- Add CI that runs `bun test` and the Python unit tests on every pull request.
- Move the docs from the smart-glasses version (`TECHSTACK.md`, `DEVELOPMENT_ROADMAP.md`, `glasses-latency-fix-agent.md`, `VOCALENS-ROADMAP.md`, the empty `DEMO.md`) into `docs/archive/`, or delete them.
- Remove the unused `PACKAGE_NAME` and `MENTRAOS_API_KEY` from `.env.example`.
- Using the app from a phone or another computer needs HTTPS, because browsers only allow the camera on `localhost` or secure origins. A deployment guide would help.
