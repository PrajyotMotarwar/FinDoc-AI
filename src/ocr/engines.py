from dataclasses import dataclass
import numpy as np

@dataclass
class OCRResult:
    engine: str
    text: str
    confidence: float

def tesseract_ocr(image: np.ndarray) -> OCRResult:
    try:
        import pytesseract
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = [x for x in data["text"] if x.strip()]
        conf = [float(x) for x in data["conf"] if x != "-1"]
        return OCRResult("Tesseract", " ".join(words), float(np.mean(conf) if conf else 0))
    except Exception as exc:
        return OCRResult("Tesseract", f"OCR unavailable: {exc}", 0)

def paddle_ocr(image: np.ndarray) -> OCRResult:
    try:
        from paddleocr import PaddleOCR
        result = PaddleOCR(use_angle_cls=True, lang="en").ocr(image, cls=True)[0] or []
        text = " ".join(line[1][0] for line in result)
        conf = [line[1][1] * 100 for line in result]
        return OCRResult("PaddleOCR", text, float(np.mean(conf) if conf else 0))
    except Exception as exc:
        return OCRResult("PaddleOCR", f"OCR unavailable: {exc}", 0)
