import base64
import json
import re
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def encode_image(image_path: str) -> str:
    """Encodes an image file to base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_price_data(image_path: str) -> dict:
    """Extracts article name (including brand if present) and price."""

    base64_image = encode_image(image_path)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract the article name (including brand if specified) "
                    "and the price in euros from the price tag image. "
                    "Return ONLY valid JSON with the keys: "
                    "article_name (string) and price_eur (float)."
                )
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is the product name and price on this label?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        max_tokens=200
    )

    text = response.choices[0].message.content
    cleaned = re.sub(r"```json|```", "", text).strip()


    data = json.loads(cleaned)


    return data