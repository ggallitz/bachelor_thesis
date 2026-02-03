import base64
import json
import re
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def encode_image(image_path: str) -> str:
    """Encodes an image file to a base64 string.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded string representation of the image.
    """
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def extract_price_data(image_path: str) -> dict:
    """Extracts product information from a price tag image using GPT-4o.

    This function reads an image from the given path, encodes it in base64,
    sends it to the GPT-4o model via OpenAI's API, and extracts structured
    product data including name, brand, price, weight, and quantity.

    Args:
        image_path: Path to the image file containing the price tag.

    Returns:
        A dictionary with the following keys:
            - product_name (str): Name of the product.
            - brand_name (str): Brand of the product.
            - price_eur (float): Price in euros.
            - net_weight_g (float): Net weight in grams.
            - quantity_units (int): Number of units or pieces.
    """
    base64_image = encode_image(image_path)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract the following information from the price tag image: "
                    "product_name (string), price_eur (float), "
                    "net_weight_g (float), quantity_units (int). "
                    "Respond only in JSON format with exactly these keys."
                )
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What information is on this price label?"},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }}
                ]
            }
        ],
        max_tokens=500
    )
    text = response.choices[0].message.content
    cleaned = re.sub(r"```json|```", "", text).strip()
    return json.loads(cleaned)
