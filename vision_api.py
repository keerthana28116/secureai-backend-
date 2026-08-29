import os
import json
import re
import requests

# Get a free key (no credit card) at: https://aistudio.google.com/apikey
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)


def call_vision_model(image_base64: str, prompt: str, media_type: str = "image/jpeg") -> dict:
    """
    Sends an image + prompt to Google's free Gemini API and returns a parsed dict.
    Replaces the old 'http://127.0.0.1:11434' Ollama call so this works from
    ANY deployed server, not just your laptop. Free tier, no credit card needed.
    """

    if not GEMINI_API_KEY:
        return {
            "summary": "Vision API key not configured on the server.",
            "objects": [],
            "text_detected": "",
            "privacy_observations": "",
            "privacy_sensitive": False,
            "risk_level": "UNKNOWN"
        }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": media_type,
                            "data": image_base64
                        }
                    }
                ]
            }
        ]
    }

    try:
        response = requests.post(
            f"{GEMINI_API_URL}?key={GEMINI_API_KEY}",
            headers={"content-type": "application/json"},
            data=json.dumps(payload),
            timeout=60
        )
        response.raise_for_status()
        result = response.json()

        model_response = (
            result["candidates"][0]["content"]["parts"][0]["text"]
        ).strip()

    except Exception as e:
        return {
            "summary": f"Vision API request failed: {str(e)}",
            "objects": [],
            "text_detected": "",
            "privacy_observations": "",
            "privacy_sensitive": False,
            "risk_level": "UNKNOWN"
        }

    try:
        return json.loads(model_response)
    except Exception:
        json_match = re.search(r"\{.*\}", model_response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except Exception:
                pass

        return {
            "summary": model_response,
            "objects": [],
            "text_detected": "",
            "privacy_observations": "",
            "privacy_sensitive": False,
            "risk_level": "UNKNOWN"
        }