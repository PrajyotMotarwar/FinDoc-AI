"""Independent OpenCV preprocessing functions for scanned documents."""
import cv2
import numpy as np

def deskew(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    coords = np.column_stack(np.where(gray < 128))
    if len(coords) < 20: return image
    angle = cv2.minAreaRect(coords[:, ::-1])[2]
    angle = -(90 + angle) if angle < -45 else -angle
    h, w = image.shape[:2]
    return cv2.warpAffine(image, cv2.getRotationMatrix2D((w/2, h/2), angle, 1), (w, h), borderMode=cv2.BORDER_REPLICATE)

def preprocess(image: np.ndarray) -> np.ndarray:
    image = deskew(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
