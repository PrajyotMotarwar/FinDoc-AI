from dataclasses import dataclass, asdict
import cv2
import numpy as np

@dataclass
class LayoutBlock:
    kind: str; x: int; y: int; width: int; height: int; confidence: float

def detect_layout(image: np.ndarray) -> list[LayoutBlock]:
    """Lightweight contour baseline; replaceable by LayoutLMv3/Donut adapters."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if w*h > 1500: blocks.append(LayoutBlock("table_or_text",x,y,w,h,0.55))
    return sorted(blocks, key=lambda b:(b.y,b.x))[:40]

def serialise(blocks: list[LayoutBlock]) -> list[dict]: return [asdict(x) for x in blocks]
