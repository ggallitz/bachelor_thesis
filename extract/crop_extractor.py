import os
import cv2
from detect.yolo_detector import detect_image

def extract_crops_from_image(img_path: str, output_dir: str = "crops", conf: float = 0.8):
    """Extracts detected price-tags from an image using YOLO and saves the cropped price-tag regions.

    Args:
        img_path: Path to the input image.
        output_dir: Directory to save the cropped images. Subfolder is created per input image.
        conf: Confidence threshold for YOLO detections.

    Raises:
        FileNotFoundError: If the image cannot be loaded.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Bild konnte nicht geladen werden: {img_path}")

    base_name = os.path.splitext(os.path.basename(img_path))[0]
    target_dir = os.path.join(output_dir, base_name)
    os.makedirs(target_dir, exist_ok=True)

    results = detect_image(img_path, conf=conf)
    boxes = results[0].boxes.xyxy.cpu().numpy()
    confidences = results[0].boxes.conf.cpu().numpy()

    for i, (box, conf_score) in enumerate(zip(boxes, confidences)):
        x1, y1, x2, y2 = map(int, box)
        crop = img[y1:y2, x1:x2]
        crop_filename = f"crop_{i}_conf_{conf_score:.2f}.jpg"
        cv2.imwrite(os.path.join(target_dir, crop_filename), crop)

    print(f"{len(boxes)} Crops gespeichert in: {target_dir}")
