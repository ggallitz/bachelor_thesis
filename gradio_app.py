import gradio as gr
from detect.yolo_detector import model as yolo_model
from extract.crop_extractor import extract_crops_from_image
from extract.data_processor import process_crop_folder, export_to_csv
import os
import glob
import shutil
import pandas as pd

# Paths
CACHE_DIR = "data/cache/crops"
CSV_PATH = "data/price_data.csv"
UPLOAD_NAME = "uploaded_image.jpg"

# Ensure cache dir exists
os.makedirs(CACHE_DIR, exist_ok=True)

# Cleanup Gradio default YOLO output
if os.path.exists("runs"):
    shutil.rmtree("runs")

def clear_crop_cache():
    """Deletes previous crop folders before new image processing."""
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR)

def process_image(image):
    """Handles full image processing pipeline (YOLO + Crops + GPT + CSV + Display)."""

    # Step 1: Clear cache BEFORE saving new image
    clear_crop_cache()

    # Step 2: Save uploaded image to cleared folder
    image_path = os.path.join(CACHE_DIR, UPLOAD_NAME)
    image.save(image_path)

    # Step 3: Detect price tags and extract crops
    extract_crops_from_image(image_path, output_dir=CACHE_DIR)

    # Step 4: Process crops of current image
    crop_folder = os.path.join(CACHE_DIR, "uploaded_image")
    df = process_crop_folder(crop_folder)

    # Step 5: Append to CSV
    if os.path.exists(CSV_PATH):
        df_all = pd.read_csv(CSV_PATH)
        df_all = pd.concat([df_all, df], ignore_index=True)
    else:
        df_all = df
    export_to_csv(df_all, CSV_PATH)

    # Step 6: YOLO visualization
    results = yolo_model.predict(image_path, conf=0.8)
    plotted_image = results[0].plot()

    return plotted_image, df

def process_video(video_path):
    """Runs YOLO detection on a video file and returns the path to the processed video."""
    if os.path.exists("runs"):
        shutil.rmtree("runs")

    yolo_model.predict(video_path, conf=0.8, stream=False, save=True)

    last_output_dir = sorted(glob.glob("runs/detect/predict*"))[-1]
    for file in os.listdir(last_output_dir):
        if file.endswith(".mp4"):
            return os.path.join(last_output_dir, file)

# Interface for Image processing
image_interface = gr.Interface(
    fn=process_image,
    inputs=gr.Image(label="Upload Image", type="pil"),
    outputs=[
        gr.Image(label="Detected Price Tags"),
        gr.Dataframe(label="Extracted Info")
    ],
    title="Price Tag Detection (Image)",
    description="Upload an image with price tags. The system detects, extracts and displays product data below."
)

# Interface for Video processing
video_interface = gr.Interface(
    fn=process_video,
    inputs=gr.Video(label="Upload Video"),
    outputs=gr.File(label="Processed Video with Bounding Boxes"),
    title="Price Tag Detection (Video)",
    description="Upload a video. YOLO detects price tags and returns a processed video file."
)

# Combine interfaces
demo = gr.TabbedInterface(
    [image_interface, video_interface],
    ["Image", "Video"]
)

if __name__ == "__main__":
    demo.launch()
