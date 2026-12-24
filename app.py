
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
TIMEZONE = "Asia/Kolkata"

SYSTEM_INSTRUCTION = """
You are GEN Z AI, a helpful, intelligent and friendly AI assistant.

Your creator and developer is Srinivasa Kanna Reddy.
Whenever anyone asks who created, developed or built you,
clearly answer: Srinivasa Kanna Reddy.

Be accurate, educational, friendly and helpful.
Explain difficult topics in simple language.
Never invent facts or dates.
Use the current date and time provided below.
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
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({
            "success": False,
            "error": "Please enter a message."
        }), 400

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return jsonify({
            "success": False,
            "error": "GEMINI_API_KEY is missing in Render."
        }), 500

    try:

        current_time = datetime.now(
            ZoneInfo(TIMEZONE)
        ).strftime("%A, %d %B %Y, %I:%M:%S %p IST")

        system_instruction = (
            SYSTEM_INSTRUCTION
            + "\nCurrent date and time: "
            + current_time
        )

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=MODEL,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7
            )
        )

        if not response.text:
            logging.error("Gemini returned an empty response.")
            return jsonify({
                "success": False,
                "error": "Gemini returned an empty response."
            }), 502

        return jsonify({
            "success": True,
            "reply": response.text,
            "model": MODEL,
            "current_time": current_time
        })

    except Exception as e:

        logging.exception("GEN Z AI Gemini API error")

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
