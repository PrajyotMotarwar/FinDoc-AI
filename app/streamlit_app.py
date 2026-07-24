"""FinDoc AI Streamlit interface.

All uploaded PDF pages are rendered and processed; page results are retained in
session state so Dashboard, Evaluation, and Robustness Lab share one analysis.
"""
from __future__ import annotations

import io
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import cer, numeric_accuracy, wer
from src.evaluation.robustness import degrade
from src.extraction.financial import chart_extract, extract_financial, to_json
from src.layout.detector import detect_layout, serialise
from src.ocr.engines import OCRResult, paddle_ocr, tesseract_ocr
from src.preprocessing.pipeline import preprocess

st.set_page_config(page_title="FinDoc AI", page_icon="FD", layout="wide")
st.markdown("""<style>.stApp{background:#0b1020;color:#e7edf8}.hero{padding:1.5rem;border-radius:16px;background:linear-gradient(120deg,#182548,#0f766e)}[data-testid='stMetric']{background:#141c32;padding:12px;border-radius:12px}</style>""", unsafe_allow_html=True)
st.sidebar.title("FinDoc AI")
page = st.sidebar.radio("Workspace", ["Dashboard", "Document Analyzer", "Chart Analyzer", "Robustness Lab", "Evaluation", "Settings"])

@dataclass
class PageAnalysis:
    page_number: int
    image: np.ndarray
    processed: np.ndarray
    paddle: OCRResult
    tesseract: OCRResult
    layout: list[dict]
    elapsed_seconds: float

    @property
    def best(self) -> OCRResult:
        return max([self.paddle, self.tesseract], key=lambda item: item.confidence)

def load_upload(uploaded_file) -> list[np.ndarray]:
    """Load every PDF page (or the single image) as RGB arrays."""
    raw = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".pdf"):
        import fitz
        document = fitz.open(stream=raw, filetype="pdf")
        try:
            pages = []
            for page in document:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                pages.append(np.array(Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")))
            if not pages:
                raise ValueError("The PDF contains no renderable pages.")
            return pages
        finally:
            document.close()
    return [np.array(Image.open(io.BytesIO(raw)).convert("RGB"))]

def analyze_document(uploaded_file) -> list[PageAnalysis]:
    pages = load_upload(uploaded_file)
    analyses: list[PageAnalysis] = []
    for index, image in enumerate(pages, start=1):
        started = time.perf_counter()
        processed = preprocess(image)
        paddle, tesseract = paddle_ocr(processed), tesseract_ocr(processed)
        analyses.append(PageAnalysis(index, image, processed, paddle, tesseract, serialise(detect_layout(image)), time.perf_counter() - started))
    return analyses

def combined_text(results: list[PageAnalysis], engine: str = "best") -> str:
    values = []
    for result in results:
        value = result.best.text if engine == "best" else getattr(result, engine).text
        values.append(f"\n--- Page {result.page_number} ---\n{value}")
    return "\n".join(values).strip()

def upload_and_analyze() -> list[PageAnalysis] | None:
    uploaded = st.file_uploader("Drop a scanned financial PDF or image", type=["png", "jpg", "jpeg", "pdf"])
    if uploaded is None:
        return st.session_state.get("analysis")
    fingerprint = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("upload_fingerprint") != fingerprint:
        with st.spinner("Reading every page and running OCR…"):
            try:
                st.session_state.analysis = analyze_document(uploaded)
                st.session_state.upload_fingerprint = fingerprint
                st.session_state.source_name = uploaded.name
            except Exception as exc:
                st.error(f"Could not process this file: {exc}")
                return None
    return st.session_state.get("analysis")

def document_summary(results: list[PageAnalysis]) -> dict:
    text = combined_text(results)
    extracted = extract_financial(text)
    return {**extracted, "source_pages": len(results), "overall_confidence": round(float(np.mean([r.best.confidence for r in results])), 2)}

def show_page_gallery(results: list[PageAnalysis]) -> None:
    selected = st.selectbox("Page", range(1, len(results) + 1), format_func=lambda n: f"Page {n}")
    result = results[selected - 1]
    left, right = st.columns(2)
    left.image(result.image, caption=f"Original — page {selected}", use_container_width=True)
    right.image(result.processed, caption=f"Preprocessed — page {selected}", use_container_width=True)

def chart_figure(values: list[float], chart_type: str, x_label: str, y_label: str) -> go.Figure:
    """Build an interactive Plotly chart from OCR-derived values."""
    series = pd.DataFrame({"Position": range(1, len(values) + 1), "Value": values})
    if chart_type == "bar":
        figure = px.bar(series, x="Position", y="Value", text_auto=".3~s")
    elif chart_type == "pie":
        figure = px.pie(series, names="Position", values="Value", hole=.35)
    elif chart_type == "area":
        figure = px.area(series, x="Position", y="Value")
    elif chart_type == "scatter":
        figure = px.scatter(series, x="Position", y="Value")
    else:
        figure = px.line(series, x="Position", y="Value", markers=True)
    figure.update_layout(
        template="plotly_dark", height=420, margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title=x_label or "Detected position", yaxis_title=y_label or "Approximate value",
        title="OCR-derived chart reconstruction",
    )
    return figure

if page == "Dashboard":
    st.markdown("<div class='hero'><h1>Financial documents, decoded.</h1><p>Every PDF page is processed, compared, and made exportable.</p></div>", unsafe_allow_html=True)
    results = upload_and_analyze()
    if results:
        summary = document_summary(results)
        best_confidences = [item.best.confidence for item in results]
        a, b, c, d = st.columns(4)
        a.metric("Pages processed", len(results)); b.metric("Best OCR confidence", f"{np.mean(best_confidences):.1f}%")
        c.metric("Layout blocks", sum(len(item.layout) for item in results)); d.metric("Pipeline time", f"{sum(item.elapsed_seconds for item in results):.2f}s")
        show_page_gallery(results)
        st.subheader("Full-document extracted text")
        st.text_area("OCR output", combined_text(results), height=260)
        st.subheader("Structured JSON")
        st.code(to_json(summary), language="json")
        st.download_button("Download JSON", to_json(summary), "findoc_extraction.json", "application/json")
        st.download_button("Download CSV", pd.DataFrame(summary["rows"]).to_csv(index=False), "findoc_rows.csv", "text/csv")

elif page == "Document Analyzer":
    st.title("Document Analyzer")
    results = upload_and_analyze()
    if results:
        show_page_gallery(results)
        rows = []
        for item in results:
            rows.extend([{**block, "page": item.page_number} for block in item.layout])
        st.subheader("Detected layout")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        compare = pd.DataFrame([{"page": r.page_number, "PaddleOCR confidence": r.paddle.confidence, "Tesseract confidence": r.tesseract.confidence} for r in results]).melt("page", var_name="engine", value_name="confidence")
        st.plotly_chart(px.bar(compare, x="page", y="confidence", color="engine", barmode="group", title="OCR confidence by page"), use_container_width=True)

elif page == "Chart Analyzer":
    st.title("Chart Analyzer")
    results = upload_and_analyze()
    if results:
        selected = st.selectbox("Chart page", range(1, len(results) + 1), format_func=lambda n: f"Page {n}")
        item = results[selected - 1]
        output = chart_extract(item.best.text)
        st.image(item.image, caption=f"Chart input — page {selected}", use_container_width=True)
        st.subheader("Chart understanding")
        left, right = st.columns([2, 1])
        with left:
            values = output["approximate_values"]
            if values:
                suggested = output["chart_type"] if output["chart_type"] in {"line", "bar", "pie", "area", "scatter"} else "line"
                chart_kind = st.selectbox("Visualize as", ["line", "bar", "area", "scatter", "pie"], index=["line", "bar", "area", "scatter", "pie"].index(suggested))
                st.plotly_chart(chart_figure(values, chart_kind, output["x_axis"], output["y_axis"]), use_container_width=True)
                st.download_button("Download chart data CSV", pd.DataFrame({"position": range(1, len(values) + 1), "value": values}).to_csv(index=False), "chart_values.csv", "text/csv")
            else:
                st.warning("No numeric values were found by OCR. Upload a higher-resolution chart or enable a vision-model adapter for richer extraction.")
        with right:
            st.json(output)
        st.caption("Values are reconstructed from OCR and should be verified against the original visual before use in financial decisions.")

elif page == "Robustness Lab":
    st.title("Robustness Lab")
    results = upload_and_analyze()
    if results:
        selected = st.selectbox("Test page", range(1, len(results) + 1), format_func=lambda n: f"Page {n}")
        source = results[selected - 1]
        if st.button("Run degradation suite", type="primary") or "robustness" not in st.session_state:
            baseline = source.best.text
            records = []
            with st.spinner("Generating degraded variants and measuring OCR…"):
                for name, image in degrade(source.image).items():
                    started = time.perf_counter()
                    result = tesseract_ocr(preprocess(image))
                    records.append({"degradation": name, "ocr_confidence": result.confidence, "CER": cer(baseline, result.text), "WER": wer(baseline, result.text), "numeric_accuracy": numeric_accuracy(baseline, result.text), "processing_seconds": time.perf_counter() - started})
            st.session_state.robustness = pd.DataFrame(records)
        data = st.session_state.robustness
        st.plotly_chart(px.line(data, x="degradation", y=["ocr_confidence", "numeric_accuracy"], markers=True, title="Accuracy vs degradation"), use_container_width=True)
        st.plotly_chart(px.bar(data, x="degradation", y=["CER", "WER"], barmode="group", title="Character and word error rates (lower is better)"), use_container_width=True)
        st.dataframe(data, use_container_width=True, hide_index=True)

elif page == "Evaluation":
    st.title("Evaluation")
    results = st.session_state.get("analysis")
    if not results:
        st.info("Analyze a document first in Dashboard or Document Analyzer. Results will be available here automatically.")
    else:
        scores = pd.DataFrame([{ "page": item.page_number, "engine": "PaddleOCR", "confidence": item.paddle.confidence, "characters": len(item.paddle.text), "seconds": item.elapsed_seconds } for item in results] + [{ "page": item.page_number, "engine": "Tesseract", "confidence": item.tesseract.confidence, "characters": len(item.tesseract.text), "seconds": item.elapsed_seconds } for item in results])
        st.plotly_chart(px.bar(scores, x="page", y="confidence", color="engine", barmode="group", title="PaddleOCR vs Tesseract"), use_container_width=True)
        st.dataframe(scores, use_container_width=True, hide_index=True)
        if "robustness" in st.session_state:
            st.subheader("Latest robustness evaluation")
            st.dataframe(st.session_state.robustness, use_container_width=True, hide_index=True)

else:
    st.title("Settings")
    st.caption("Set API keys in `.env` and restart the container. Never place keys in the interface or commit them.")
    st.code("VISION_PROVIDER=claude\nANTHROPIC_API_KEY=...", language="bash")
