# Getting started

This guide takes a fresh clone to a running app. It then covers the optional local sign classifier: running the service, recording training clips, and training a model.

## Requirements

| Need | For | Notes |
| --- | --- | --- |
| [Bun](https://bun.sh) 1.x | The web app and API server | Runs TypeScript directly; no build step |
| Chrome or Safari, current version | Camera, microphone, speech output | The camera works on `localhost` without HTTPS |
| Gemini API key | Visual answers, translation, the sign fallback | Get one from [Google AI Studio](https://aistudio.google.com/apikey) |
| OpenAI API key (optional) | Whisper transcription of spoken questions | Without it, Gemini transcribes the audio |
| Python 3.9+ (optional) | The local sign classifier service and training | FastAPI and uvicorn only; no GPU |
| `faster-whisper` (optional) | Offline transcription as a last fallback | Install it into the same Python if you want it |

macOS is the tested platform. Linux should work, since nothing in the app is macOS-specific.

## 1. Install and configure

```bash
git clone https://github.com/MenPeko/whiteboard-reader-tts.git
cd whiteboard-reader-tts
bun install
cp .env.example .env
```

Edit `.env`. Only `GEMINI_API_KEY` is required.

```env
PORT=3333
NODE_ENV=development
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_KEY=your_openai_api_key
```

`.env` is in `.gitignore`. Never commit it.

### Environment variables

| Variable | Default | What it does |
| --- | --- | --- |
| `PORT` | `3333` | Port for the page and the API |
| `NODE_ENV` | `development` | `production` turns off hot reload |
| `GEMINI_API_KEY` | none (required) | Gemini key for answers, OCR, translation and the sign fallback |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model for visual answers. If your key can't use it, the app finds another `generateContent` model |
| `GEMINI_SIGN_MODEL` | `gemini-1.5-flash` | Model for the sign fallback; falls back to `gemini-2.5-flash` and `gemini-2.0-flash` |
| `OPENAI_API_KEY` | none | Enables Whisper (`whisper-1`) for spoken questions |
| `SIGN_CLASSIFIER_URL` | `http://127.0.0.1:8001/classify-sign-sequence` | Where the local classifier service listens |
| `SIGN_CLASSIFIER_TIMEOUT_MS` | `2000` | How long the server waits for the classifier before using Gemini |
| `SIGN_CLASSIFIER_DISABLED` | unset | Set to skip the classifier and send every sign to Gemini |
| `SIGN_TRAINING_DATA_DIR` | `./data/sign-samples` | Where captured training clips are saved |
| `SIGN_TRAINING_SESSION` | unset | Save captured clips into a named evaluation session instead (see the [evaluation plan](SIGN_EVAL_PLAN.md)) |
| `SIGN_DEBUG_OVERLAY` | unset | `true` shows the handedness debug overlay |
| `SIGN_CAPTURE_HOLISTIC_MODEL_COMPLEXITY` | app default | Overrides MediaPipe Holistic's model complexity |
| `PYTHON_BIN` | `.venv/bin/python`, then `python3` | Python used by the dev scripts and local transcription |

`.env.example` also lists one more variable. `VOCALENS_COMPARE_MODEL` is read only by `scripts/vocalens/compare-vision.ts`, which compares Gemini with an OpenAI vision model. The app itself doesn't use it.

### How spoken questions are transcribed

The server tries each provider in order, and moves on if one is missing or fails:

1. OpenAI Whisper, if `OPENAI_API_KEY` is set.
2. Gemini audio transcription, if `GEMINI_API_KEY` is set.
3. Local `faster-whisper`, if the Python in `PYTHON_BIN` can import it.

## 2. Run the app

```bash
bun run dev
```

Open http://localhost:3333 and allow the camera and microphone. That one process serves the page, the API, server-sent events and the MediaPipe files.

- **Written Text:** press and hold the button, ask a question, and release. The answer is spoken in the browser. A slider sets the speech rate.
- **Live Sign:** switch modes and sign with your hands in view. The skeleton overlay shows what MediaPipe tracks. The result panel shows whether the local classifier or Gemini answered, and with what confidence.

Without the classifier service, every sign goes to Gemini. The result panel's **Recognition path** then says "Gemini Fallback" instead of "Local Classifier".

### The all-in-one script

```bash
bun run dev-start    # runs the tests, then starts the server, the classifier and an ngrok tunnel where it can
bun run dev-stop
bun run dev-restart
```

- `dev-start` runs `bun test` first. If the tests fail, it says so and starts the server anyway.
- It starts the classifier in the background if `.venv` has FastAPI and uvicorn.
- It starts an ngrok tunnel only if `ngrok` is installed. You don't need the tunnel to use the app.

Logs are written to `.devserver.log` and `.sign-classifier.log`.

## 3. Run the local sign classifier (optional)

```bash
python3 -m venv .venv
.venv/bin/pip install -r sign_classifier_service/requirements.txt
.venv/bin/python -m uvicorn sign_classifier_service.app:app --host 127.0.0.1 --port 8001
```

Check that it's up:

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/metadata   # metadata for the loaded model
```

The service loads the model named in `data/sign-models/active-model.json`. A fresh clone has that pointer, but not the model file it names, because trained weights are not committed.

Without a trained model, the service falls back to an older nearest-neighbor matcher over any clips in `data/sign-samples/`. With no clips either, it returns `no_sign` and the app uses Gemini. Train a model with the next step.

## 4. Record clips and train a model

1. **Record.** In Live Sign, find the **Dataset Capture** panel and switch it from "Translation Mode" to **"Label Capture On"**. Pick a label, then sign it repeatedly. Each finished sequence is saved under `data/sign-samples/<label>/` as landmark JSON plus two preview images. The panel shows a count per sign.
2. **Record each sign about 20 times or more**, and keep the counts roughly even across the eight signs. Move a little between takes and change your distance from the camera. The trainer warns when one sign has more than twice the clips of another.
3. **Train:**

   ```bash
   bun run sign:train-model
   ```

   This writes a versioned model to `data/sign-models/core-sign-<timestamp>.json`, a metrics file, and an updated `active-model.json` pointer. The service reloads the new model on the next request.
4. **Turn off Label Capture** and test in Live Sign.

The validation accuracy the trainer prints comes from a random split of clips from the same sessions. It is optimistic and is not a held-out score. For held-out numbers, use the evaluation harness: [sign_classifier_service/README.md](../sign_classifier_service/README.md) and [SIGN_EVAL_PLAN.md](SIGN_EVAL_PLAN.md).

To add ASL Citizen clips to training, follow the ASL Citizen steps in the classifier service README. The dataset is a 42.8 GB download under a non-commercial research license; read [DATA_LICENSES.md](DATA_LICENSES.md) first.

## 5. Tests

```bash
bun test
.venv/bin/python -m unittest discover -s sign_classifier_service -p 'test_*.py' -t .
```

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Camera or mic is blocked | The browser permission was denied | Allow both for `localhost:3333` in the browser's site settings, then reload |
| Every sign says "Gemini Fallback" under Recognition path | The classifier service isn't running, or has no model | Start it (step 3) and train a model (step 4) |
| The classifier answers `no_sign` with reason `extractor_mismatch` | The model was trained with a different landmark extractor version than the browser sends | Retrain on clips recorded with the current app. The version is in `src/sign/extractor-version.ts` |
| Gemini errors about the model | Your key can't use the configured model | Set `GEMINI_MODEL` to a model your key can use, or leave it unset so the app picks one |
| No sound | The browser has no voice loaded, or the tab is muted | Try Chrome. Check the speech-rate slider and the tab's mute setting |
| Port 3333 is busy | Another process is using it | Set `PORT` in `.env`, or stop that process (`bun run dev-stop`) |

Two developer switches live in the page's `localStorage`:

- `sign:debug-timing` = `1` logs Holistic timing every 60 frames.
- `sign:experiment-tracking-confidence` = a value between 0 and 1 overrides Holistic's tracking confidence. Clips captured this way get a different extractor stamp, so don't record training clips with it on.

The Written Text button still says "phone camera." It uses whatever camera the browser opens, which is the laptop camera by default.
