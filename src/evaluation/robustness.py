import cv2
import numpy as np

def degrade(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return deterministic, named document-quality degradation variants."""
    h, w = image.shape[:2]
    noise = np.random.default_rng(42).normal(0, 18, image.shape).astype(np.int16)
    gaussian = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    salt_pepper = image.copy()
    mask = np.random.default_rng(7).random((h, w))
    salt_pepper[mask < .012] = 255
    salt_pepper[mask > .988] = 0
    encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 28])[1]
    jpeg = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    source = np.float32([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    target = np.float32([[w*.04, h*.02], [w*.96, h*.05], [w*.02, h*.96], [w*.98, h*.98]])
    return {
        "original": image,
        "rotation": cv2.warpAffine(image, cv2.getRotationMatrix2D((w / 2, h / 2), 4, 1), (w, h)),
        "blur": cv2.GaussianBlur(image, (7, 7), 0),
        "gaussian_noise": gaussian,
        "salt_pepper_noise": salt_pepper,
        "jpeg_compression": jpeg,
        "perspective_distortion": cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, target), (w, h)),
        "low_resolution": cv2.resize(cv2.resize(image, (max(1, w // 3), max(1, h // 3))), (w, h)),
    }
