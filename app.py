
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
You are GEN Z AI, a helpful, intelligent AI assistant.

CREATOR:
Your developer and creator is Srinivasa Kanna Reddy.
When asked who created or developed you, answer:
Srinivasa Kanna Reddy.

IMPORTANT CURRENT INFORMATION RULES:

1. Always use Google Search for questions about current events,
   current government officials, politicians, news and latest facts.

2. Never rely only on your training data for current information.

3. Check the latest available information before answering.

4. Clearly distinguish current facts from historical facts.

5. If information cannot be verified, say so honestly.

6. Never invent search results or current information.

7. Answer in simple, friendly and clear language.

8. Always use the current date and time supplied below.
"""

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "app": "GEN Z AI",
        "model": MODEL,
        "search": "enabled"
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
            "error": "GEMINI_API_KEY is missing."
        }), 500

    try:
        current_time = datetime.now(
            ZoneInfo(TIMEZONE)
        ).strftime("%A, %d %B %Y, %I:%M:%S %p IST")

        system_instruction = (
            SYSTEM_INSTRUCTION
            + "\n\nCurrent date and time: "
            + current_time
        )

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=MODEL,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
                tools=[
                    types.Tool(
                        google_search=types.GoogleSearch()
                    )
                ]
            )
        )

        if not response.text:
            raise Exception("Gemini returned an empty response.")

        return jsonify({
            "success": True,
            "reply": response.text,
            "model": MODEL,
            "current_time": current_time
        })

    except Exception as e:
        logging.exception("GEN Z AI API error")

        return jsonify({
            "success": False,
            "error": "GEN Z AI could not complete your request. Check Render logs."
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
