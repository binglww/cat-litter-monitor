from pathlib import Path

import cv2


def thumbnail_jpeg(path: Path) -> bytes | None:
    image = cv2.imread(str(path))
    if image is None:
        return None
    height, width = image.shape[:2]
    if width > 320:
        image = cv2.resize(image, (320, round(height * 320 / width)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes() if ok else None
