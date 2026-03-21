import os
import pandas as pd
from extract.gpt_extractor import extract_price_data


def process_crop_folder(crops_folder: str) -> pd.DataFrame:
    """Processes crop images and extracts article name and price."""

    data = []

    for filename in os.listdir(crops_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            img_path = os.path.join(crops_folder, filename)

            try:
                result = extract_price_data(img_path)
            except Exception as e:
                result = {"error": str(e)}

            result["filename"] = filename
            data.append(result)

    df = pd.DataFrame(data)

    # Keep only relevant columns
    cols = ["article_name", "price_eur"]
    df = df.reindex(columns=[col for col in cols if col in df.columns])

    return df


def export_to_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)