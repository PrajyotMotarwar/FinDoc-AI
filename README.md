# FinDoc AI

Production-oriented multimodal financial-document and chart understanding, with scan preprocessing, dual OCR, layout detection, structured JSON extraction and degradation testing.

```mermaid
flowchart LR
  U[PDF / image] --> P[OpenCV preprocessing]
  P --> O[PaddleOCR + Tesseract]
  O --> L[Layout detector]
  L --> E[Structured extractor]
  E --> D[Streamlit dashboard / JSON / CSV]
  P --> R[Robustness lab]
```

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost:8501`. For local development, create a Python 3.12 environment, install `requirements.txt`, then run `streamlit run app/streamlit_app.py`.

## Architecture

Each subsystem is independently importable: `preprocessing`, `ocr`, `layout`, `extraction`, and `evaluation`. The default structured extractor is deterministic for safe offline demos. Configure `VISION_PROVIDER` and an API key to introduce a Claude/OpenAI vision adapter in a deployment environment; keys stay exclusively in `.env`.

## Data and evaluation

Place source samples in `data/raw/` and labelled samples in `data/ground_truth/`. The metric contract includes CER, WER, field accuracy, numeric accuracy and elapsed processing time. Robustness Lab applies rotation, blur, Gaussian noise and downsampling automatically.

## Screenshots

_Add dashboard and robustness screenshots here before publishing._

## Future improvements

- Add trained LayoutLMv3 and Donut inference adapters with model versioning.
- Add JSON-schema validation and human review workflow.
- Add CI, dataset registry, experiment tracking and authenticated deployment.
