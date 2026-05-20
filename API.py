"""
API.py
------
Flask REST API — Python RAG Chatbot Backend
Bridges the HTML/CSS/JS frontend with the Chatbot.py RAG pipeline

Run with: python API.py
Server starts at: http://localhost:5000

Requirements:
    pip install flask flask-cors
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from Chatbot import ask

# ── Initialize Flask app ──────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow requests from the HTML frontend


# ── Health check route ────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status":  "running",
        "message": "Python Chatbot API is live!",
    })


# ── Chat route — receives question, returns answer ────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    try:
        # Get question from request body
        data     = request.get_json()
        question = data.get("question", "").strip()

        # Validate input
        if not question:
            return jsonify({"error": "Question cannot be empty"}), 400

        if len(question) > 1000:
            return jsonify({"error": "Question too long (max 1000 characters)"}), 400

        # Get answer from RAG pipeline
        answer = ask(question)

        return jsonify({
            "question": question,
            "answer":   answer,
            "status":   "success",
        })

    except Exception as e:
        return jsonify({
            "error":  "Something went wrong. Please try again.",
            "detail": str(e),
            "status": "error",
        }), 500


# ── Run the server ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Python Chatbot API")
    print("  Running at: http://localhost:5000")
    print("  Open frontend/index.html in your browser")
    print("=" * 55)
    
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)