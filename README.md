# EmotiVoice — Speech Emotion Recognition

End-to-end deep-learning system that classifies 8 emotions
(**Happy 😊 · Sad 😢 · Angry 😠 · Fear 😨 · Neutral 😐 · Surprise 😲 · Disgust 🤢 · Calm 😌**)
from speech audio.

```
frontend/   React + TanStack Start + Tailwind + Recharts dashboard (this app)
backend/    FastAPI inference server (app.py) and training pipeline (train.py)
dataset/    RAVDESS / TESS / EMO-DB .wav files (not committed)
saved_models/  Trained .h5 models
reports/    Training curves, confusion matrix, metrics.json
notebooks/  Exploratory analysis
```

## 1. Frontend (this Lovable project)

```bash
bun install
bun run dev
```

The dashboard runs entirely client-side and ships with a deterministic
mock classifier (`src/lib/audio.ts → predictFromFeatures`) so the UI is
fully interactive without a backend. To use the real Keras model, point
`VITE_API_URL` at the FastAPI server and replace the mock call with a
`fetch(\`\${API}/predict\`, { method: "POST", body: formData })` in
`src/routes/index.tsx`.

## 2. Backend (FastAPI + Keras)

```bash
cd backend
pip install -r requirements.txt

# Train all three architectures
python train.py --data ../dataset --epochs 80 --batch 32

# Serve the best model
uvicorn app:app --reload --port 8000
```

### REST API

| Method | Path        | Body              | Response                                                |
|--------|-------------|-------------------|---------------------------------------------------------|
| POST   | `/predict`  | multipart `file`  | `{ emotion, confidence, probabilities, features, ... }` |
| POST   | `/record`   | multipart `file`  | alias for `/predict` (microphone recordings)            |
| GET    | `/history`  | —                 | `{ items: [...] }` (last 50 predictions)                |
| GET    | `/health`   | —                 | `{ status: "ok", model_loaded, emotions }`              |

Example response:

```json
{
  "emotion": "Happy",
  "confidence": 96.8,
  "probabilities": {
    "Happy": 96.8, "Sad": 1.4, "Neutral": 0.8, "Angry": 0.5,
    "Fear": 0.3, "Disgust": 0.1, "Surprise": 0.1, "Calm": 0.1
  }
}
```

## 3. Datasets

| Source   | Layout                                | Labels via                  |
|----------|----------------------------------------|------------------------------|
| RAVDESS  | `Actor_XX/03-01-EE-...-XX-YY.wav`      | filename position 3 (`EE`)   |
| TESS     | `OAF_<word>_<emotion>.wav`             | `<emotion>` suffix           |
| EMO-DB   | `03a01Fa.wav`                          | character at index 5         |

Drop the unzipped corpora anywhere under `dataset/` — the loader recursively
scans `*.wav`.

## 4. Deep-learning pipeline

1. Load `.wav` → mono → resample to 22 050 Hz → trim silence → normalize.
2. Extract 40-MFCC matrix of shape `(40 × 174)`.
3. Train three architectures with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau:
   - CNN (3× Conv2D + BN + MaxPool)
   - LSTM (2-layer stacked)
   - **CNN + LSTM hybrid** ← production
4. Evaluate on the held-out 10 % test split → Accuracy · Precision · Recall · F1 · ROC-AUC · Confusion Matrix.

## 5. Deployment

- **Frontend** → Vercel (this repo as a TanStack Start app, also runs on Cloudflare Workers).
- **Backend** → Render or Railway (Dockerfile or `pip install -r backend/requirements.txt && uvicorn backend.app:app --host 0.0.0.0 --port $PORT`).

Set the frontend env var `VITE_API_URL=https://your-backend.onrender.com`.
