
import os
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)

MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION = """
You are GEN Z AI, a helpful and friendly AI assistant.

Your creator is Srinivasa Kanna Reddy.
If asked who created you, answer Srinivasa Kanna Reddy.

Answer accurately and clearly.
Never invent current information.
For current events, use Google Search when available.
If current information cannot be verified, say so.
"""

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "GEN Z AI",
        "model": MODEL
    })


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({
            "success": False,
            "error": "Please enter a message."
        }), 400

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return jsonify({
            "success": False,
            "error": "Gemini API key is missing."
        }), 500

    try:
        current_time = datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).strftime("%A, %d %B %Y, %I:%M %p IST")

        instruction = (
            SYSTEM_INSTRUCTION
            + "\nCurrent date and time: "
            + current_time
        )

        client = genai.Client(api_key=api_key)

        config = types.GenerateContentConfig(
            system_instruction=instruction,
            temperature=0.3
        )

        search_used = False

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=message,
                config=types.GenerateContentConfig(
                    system_instruction=instruction,
                    temperature=0.3,
                    tools=[
                        types.Tool(
                            google_search=types.GoogleSearch()
                        )
                    ]
                )
            )
            search_used = True

        except Exception:
            logging.exception("Google Search request failed")

            response = client.models.generate_content(
                model=MODEL,
                contents=message,
                config=config
            )

        if not response.text:
            raise Exception("Empty Gemini response")

        return jsonify({
            "success": True,
            "reply": response.text,
            "model": MODEL,
            "search_used": search_used,
            "current_time": current_time
        })

    except Exception as e:
        logging.exception("Gemini request failed")

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
