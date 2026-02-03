from ultralytics import YOLO

model = YOLO("detect/weights/best.pt")

def detect_image(path: str, conf: float = 0.8):
    """Runs object detection on a single image using the loaded YOLO model.

    Args:
        path: Path to the input image file.
        conf: Confidence threshold for detections (default is 0.8).

    Returns:
        A list of detection results (e.g., bounding boxes, confidence scores).
    """
    results = model(path, conf=conf)
    return results


def detect_video(path: str, conf: float = 0.6):
    """Runs object detection on a video file using the loaded YOLO model.

    Args:
        path: Path to the input video file.
        conf: Confidence threshold for detections (default is 0.6).

    Returns:
        A list of detection results for the video frames.
        The annotated video is saved to disk automatically.
    """
    results = model.predict(source=path, conf=conf, save=True, show=False)
    return results

