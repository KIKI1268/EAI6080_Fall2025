# models/qwen2_5_vl_7b_instruct.py
# Compatible with the assignment structure but implemented using Ollama's LLaVA model
# This version supports both text and image input.

import requests
import json
import base64
import os

# Local Ollama API endpoint
OLLAMA_API = "http://localhost:11434/api/generate"

# Use LLaVA model from Ollama (supports image input)
# You can change this to "llava:7b" or "bakllava:7b" if you have less GPU memory
MODEL_NAME = "llava:13b"

def predict(row):
    """Run prediction using LLaVA model through Ollama API."""
    question = row.get("question", "")
    image_path = row.get("image_path", None)

    if not question.strip():
        return "ERROR: Empty question."

    # Build the payload for Ollama API
    data = {
        "model": MODEL_NAME,
        "prompt": question,
        "stream": False
    }

    # Encode image if provided
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode("utf-8")
        data["images"] = [img_data]

    try:
        response = requests.post(OLLAMA_API, json=data)
        if response.status_code == 200:
            result = response.json().get("response", "").strip()
            return result or "ERROR: Empty response"
        else:
            return f"ERROR: HTTP {response.status_code}: {response.text}"
    except Exception as e:
        return f"ERROR: {e}"


if __name__ == "__main__":
    # Local test example (replace with your own image path if needed)
    row = {"question": "What is in this image?", "image_path": "test.jpg"}
    print(predict(row))

