import os
import pandas as pd
from extract.gpt_extractor import extract_price_data

def process_crop_folder(crops_folder: str) -> pd.DataFrame:
    """Processes all image files in a folder and extracts structured product data.

    This function iterates through all supported image files in the specified folder,
    extracts price tag information using a language model, and returns the results
    as a pandas DataFrame with standardized column names.

    Args:
        crops_folder: Path to the folder containing crop images (e.g., YOLO outputs).

    Returns:
        A pandas DataFrame with one row per image, containing:
            - product_name (str)
            - brand_name (str)
            - price_eur (float)
            - net_weight_g (float)
            - quantity_units (int)
    """
    data = []

    for filename in os.listdir(crops_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(crops_folder, filename)
            try:
                result = extract_price_data(img_path)
            except Exception as e:
                result = {"Fehler": str(e)}

            result["Dateiname"] = filename
            data.append(result)

    df = pd.DataFrame(data)

    cols = ["product_name", "brand_name", "price_eur", "net_weight_g", "quantity_units"]
    df = df.reindex(columns=[col for col in cols if col in df.columns])

    return df

def export_to_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)
