# VocaLens

Point a camera, ask a question, and hear the answer. Sign in ASL, and the laptop says it out loud.

VocaLens is a local web app built as the capstone for CSC 603/803, Generative AI, at San Francisco State University in Fall 2026. It has two modes:

- **Written Text** is for blind and low-vision users. Hold a button, ask about what the camera sees, and hear a short spoken answer.
- **Live Sign** is for ASL signers. The app recognizes eight signs and speaks the English.

[![VocaLens demo video: Live Sign recognizing AGAIN with the MediaPipe skeleton overlay](docs/media/demo-poster.jpg)](demo/vocalens-demo.mp4)

**[Watch the demo (1:42)](demo/vocalens-demo.mp4)** · **[Capstone slides (PDF)](docs/slides/VocaLens-capstone-slides.pdf)**

## How it works

```mermaid
flowchart LR
  Cam[Laptop camera and mic] --> Browser
  Browser -->|frame + question audio| Server[Bun server :3333]
  Browser -->|MediaPipe landmarks| Server
  Server --> Whisper[Whisper: speech to text]
  Server --> Gemini[Gemini: visual answers and sign fallback]
  Server --> Classifier[Local sign classifier :8001]
  Server -->|answer text| Browser
  Browser --> Speech[Browser speech output]
```

- **Written Text.** The browser captures one frame and the spoken question. Whisper transcribes the question. Gemini 2.5 Flash streams an answer about the frame, and the browser speaks each sentence as it arrives. A follow-up question reuses the same frame.
- **Live Sign.** MediaPipe Holistic tracks hands, pose and face in the browser. When a sign ends, the landmark sequence goes to a local softmax classifier trained in this repo.
  - The classifier's answer is spoken only if its top score is at least 0.80 and at least 0.15 ahead of the runner-up.
  - Otherwise Gemini reads a grid of frames and returns English, or `NO_SIGN_FOUND`.

Everything runs as one Bun process on `localhost:3333`, plus an optional Python service for the classifier. See [ARCHITECTURE.md](ARCHITECTURE.md) for the request flows.

## Results

The sign classifier was scored on clips held out from training: recordings from our own camera, and ASL Citizen's official test signers. Numbers in parentheses are 95% bootstrap intervals.

| Training data | Training clips | Our held-out clips (n = 164) | ASL Citizen test signers (n = 78) |
| --- | ---: | --- | --- |
| Our recordings only | 160 | 59.2% (51.8–66.5) | 43.6% (33.3–53.8) |
| Our recordings + ASL Citizen | 301 | **81.1%** (75.0–86.6) | **74.4%** (62.8–83.3) |

Those numbers come from the 2026-11-15 runs in [docs/SIGN_RESULTS.md](docs/SIGN_RESULTS.md). The model currently promoted in the app has not been scored on held-out data yet. The method, leak checks and caveats are in [docs/SIGN_CLASSIFIER.md](docs/SIGN_CLASSIFIER.md).

## Quick start

You need [Bun](https://bun.sh), a [Gemini API key](https://aistudio.google.com/apikey), and Chrome or Safari.

```bash
git clone https://github.com/MenPeko/whiteboard-reader-tts.git
cd whiteboard-reader-tts
bun install
cp .env.example .env   # then set GEMINI_API_KEY (and OPENAI_API_KEY for Whisper)
bun run dev
```

Open http://localhost:3333 and allow the camera and microphone.

**Gemini handles every sign until you train a model.** A fresh clone has no trained classifier weights, because the weights and training data are not in the repository. To get the fast local classifier, set up the Python service, record some signs, and train a model. Steps are in [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

## Documentation

| Doc | What it covers |
| --- | --- |
| [Getting started](docs/GETTING_STARTED.md) | Requirements, setup, environment variables, running the classifier service, recording and training, tests, troubleshooting |
| [Architecture](ARCHITECTURE.md) | Server, routes, Written Text and Live Sign request flows, Gemini helpers |
| [Sign classifier](docs/SIGN_CLASSIFIER.md) | Features, the training math, the confidence gate, the model file format, evaluation |
| [Evaluation plan](docs/SIGN_EVAL_PLAN.md) and [results](docs/SIGN_RESULTS.md) | Held-out test sets, leak checks, keep rule, generated results |
| [Classifier service](sign_classifier_service/README.md) | Python service commands: train, evaluate, held-out experiments, ASL Citizen extraction |
| [Recommended additions](docs/RECOMMENDED_ADDITIONS.md) | What to build next: data, model, evaluation, accessibility, privacy |
| [Dataset licenses](docs/DATA_LICENSES.md) | What the dataset terms allow, and what may be committed |
| [Privacy policy](PRIVACY-POLICY.md) | What the app sends to Google and OpenAI, and what stays local |

## Data and privacy

- **What leaves the laptop.** Camera frames and question text go to the Google Gemini API, and spoken questions go to the OpenAI Whisper API. When the sign classifier is unsure, a grid of sign frames also goes to Gemini. Signs the classifier recognizes stay on the machine.
- **Datasets are not included.** No dataset clips, extracted landmarks, recordings or trained weights are committed; `.gitignore` keeps `data/` local. Everything under `docs/` and `reports/` is aggregate numbers only.
- **ASL Citizen** is used under the Microsoft Research license for non-commercial research and is not redistributed here. If you use it, cite:

```bibtex
@article{desai2023asl,
  title={ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition},
  author={Desai, Aashaka and Berger, Lauren and Minakov, Fyodor O and Milan, Vanessa and Singh, Chinmay and Pumphrey, Kriston and Ladner, Richard E and Daum{\'e} III, Hal and Lu, Alex X and Caselli, Naomi and Bragg, Danielle},
  journal={arXiv preprint arXiv:2304.05934},
  year={2023}
}
```

## Limitations

- Live Sign recognizes 8 isolated signs: wait, help, yes, no, stop, again, thank you, please. It does not translate sentences or ASL grammar.
- Our own training clips come from very few signers and are mostly right-hand led. Accuracy for other signers, and for left-handed signers, is likely lower.
- The confidence scores are not calibrated, and there are no "not a sign" clips yet, so the false-alarm rate on ordinary movement is unknown.
- The visual answers have not been graded on a benchmark. A VizWiz grading harness and a word-error-rate script exist in `scripts/vocalens/` but have not been run.

## Team

Calvin Phetsoumphou, Juan Navarro Jr and Prag Gupta. CSC 603/803 Generative AI, San Francisco State University, Fall 2026.

## License

[MIT](LICENSE). The MediaPipe runtime files in `public/mediapipe/` are Google's and are distributed under the Apache License 2.0.
