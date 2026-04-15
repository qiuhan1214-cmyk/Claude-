"""
app.py
------
Flask backend for the X AI Tutorial Extractor.

Routes:
    GET /               → serves index.html
    GET /api/health     → {"status": "ok", "bearer_token_set": true/false}
    GET /api/tutorials  → fetch and return AI tutorial tweets as JSON

Query parameters for /api/tutorials:
    hours        (int, default 24)   look-back window
    max_results  (int, default 100)  total tweet cap (server-side max 500)
    min_likes    (int, default 0)    filter tweets with fewer likes
    min_retweets (int, default 0)    filter tweets with fewer retweets
    category     (str, optional)     filter to a single category label

Run:
    python app.py
    # or: FLASK_DEBUG=true python app.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS

load_dotenv()

from extract_x_tutorials import (  # noqa: E402 — import after load_dotenv
    AuthenticationError,
    NetworkError,
    QueryError,
    RateLimitError,
    XAPIError,
    extract_tutorials,
)

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ---------------------------------------------------------------------------
# Mock fixture (used when MOCK_MODE=true)
# ---------------------------------------------------------------------------

MOCK_TWEETS = [
    {
        "id": "mock_001",
        "text": "Just published a comprehensive tutorial on building RAG systems with LangChain and OpenAI. Covers chunking strategies, vector stores, and retrieval patterns. Link in bio! #AITutorial #RAG #LangChain",
        "author_name": "AI Engineer",
        "author_username": "ai_engineer_dev",
        "author_profile_image": "",
        "author_verified": False,
        "url": "https://twitter.com/ai_engineer_dev/status/mock_001",
        "created_at": "2026-04-15T10:00:00.000Z",
        "likes": 342,
        "retweets": 89,
        "replies": 27,
        "impressions": 12400,
        "media_urls": [],
        "category": "RAG / Retrieval",
    },
    {
        "id": "mock_002",
        "text": "Thread: How to fine-tune Llama 3 on your own dataset using LoRA and QLoRA. Step-by-step guide with code examples. Perfect for beginners! 🧵 #LLM #FineTuning #AITutorial",
        "author_name": "ML Practitioner",
        "author_username": "ml_practitioner",
        "author_profile_image": "",
        "author_verified": True,
        "url": "https://twitter.com/ml_practitioner/status/mock_002",
        "created_at": "2026-04-15T08:30:00.000Z",
        "likes": 891,
        "retweets": 234,
        "replies": 61,
        "impressions": 45000,
        "media_urls": [],
        "category": "Fine-tuning",
    },
    {
        "id": "mock_003",
        "text": "Prompt engineering masterclass (free): Learn zero-shot, few-shot, chain-of-thought, and tree-of-thought prompting. Includes 50+ real examples. #PromptEngineering #ChatGPT",
        "author_name": "Prompt Wizard",
        "author_username": "prompt_wizard_ai",
        "author_profile_image": "",
        "author_verified": False,
        "url": "https://twitter.com/prompt_wizard_ai/status/mock_003",
        "created_at": "2026-04-15T06:15:00.000Z",
        "likes": 1203,
        "retweets": 445,
        "replies": 88,
        "impressions": 67000,
        "media_urls": [],
        "category": "Prompt Engineering",
    },
    {
        "id": "mock_004",
        "text": "NEW: Deep learning from scratch using PyTorch. This tutorial covers neural networks, backpropagation, CNNs, and attention mechanisms. Great for students! #DeepLearning #PyTorch",
        "author_name": "DL Teacher",
        "author_username": "dl_teacher_ai",
        "author_profile_image": "",
        "author_verified": False,
        "url": "https://twitter.com/dl_teacher_ai/status/mock_004",
        "created_at": "2026-04-15T04:00:00.000Z",
        "likes": 567,
        "retweets": 145,
        "replies": 43,
        "impressions": 23000,
        "media_urls": [],
        "category": "Deep Learning",
    },
    {
        "id": "mock_005",
        "text": "Machine learning for beginners: A practical guide to scikit-learn. We cover classification, regression, clustering, and model evaluation. Free resource! #MachineLearning #sklearn",
        "author_name": "ML Basics",
        "author_username": "ml_basics_101",
        "author_profile_image": "",
        "author_verified": False,
        "url": "https://twitter.com/ml_basics_101/status/mock_005",
        "created_at": "2026-04-15T02:45:00.000Z",
        "likes": 289,
        "retweets": 76,
        "replies": 19,
        "impressions": 9800,
        "media_urls": [],
        "category": "Machine Learning",
    },
    {
        "id": "mock_006",
        "text": "How I built a Stable Diffusion image generation pipeline in 100 lines of Python. Tutorial covers model loading, inference, and custom prompts. #GenerativeAI #StableDiffusion",
        "author_name": "GenAI Dev",
        "author_username": "genai_dev_xyz",
        "author_profile_image": "",
        "author_verified": False,
        "url": "https://twitter.com/genai_dev_xyz/status/mock_006",
        "created_at": "2026-04-14T22:00:00.000Z",
        "likes": 723,
        "retweets": 198,
        "replies": 55,
        "impressions": 31000,
        "media_urls": [],
        "category": "Generative AI",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _int_param(name: str, default: int, min_val: int = 0, max_val: int = 10_000) -> int:
    raw = request.args.get(name, str(default))
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(min_val, min(val, max_val))


def _error_response(status: int, code: str, message: str, **extra) -> tuple[Response, int]:
    body = {"status": "error", "code": code, "message": message, **extra}
    return jsonify(body), status


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/health")
def health():
    token_set = bool(os.environ.get("BEARER_TOKEN", "").strip())
    mock_mode = os.environ.get("MOCK_MODE", "false").lower() == "true"
    return jsonify({
        "status": "ok",
        "bearer_token_set": token_set,
        "mock_mode": mock_mode,
    })


@app.route("/api/tutorials")
def tutorials():
    hours = _int_param("hours", 24, min_val=1, max_val=168)
    max_results = _int_param("max_results", 100, min_val=1, max_val=500)
    min_likes = _int_param("min_likes", 0)
    min_retweets = _int_param("min_retweets", 0)
    category_filter = request.args.get("category", "").strip()

    mock_mode = os.environ.get("MOCK_MODE", "false").lower() == "true"

    if mock_mode:
        tweets = list(MOCK_TWEETS)
        fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        try:
            result = extract_tutorials(max_results=max_results, hours_back=hours)
        except AuthenticationError as exc:
            return _error_response(
                401, "auth_failed",
                "Invalid or missing Bearer Token. Set BEARER_TOKEN in your .env file.",
            )
        except RateLimitError as exc:
            extra = {}
            if exc.retry_after:
                extra["retry_after"] = exc.retry_after
            return _error_response(
                429, "rate_limited",
                f"X API rate limit reached. {f'Retry after {exc.retry_after}.' if exc.retry_after else 'Try again later.'}",
                **extra,
            )
        except QueryError as exc:
            return _error_response(400, "bad_query", str(exc))
        except NetworkError as exc:
            return _error_response(503, "network_error", f"Could not reach X API: {exc}")
        except XAPIError as exc:
            return _error_response(503, "api_error", str(exc))

        tweets = result["tweets"]
        fetched_at = result["fetched_at"]

    # Server-side filtering
    if min_likes > 0:
        tweets = [t for t in tweets if t["likes"] >= min_likes]
    if min_retweets > 0:
        tweets = [t for t in tweets if t["retweets"] >= min_retweets]
    if category_filter:
        tweets = [t for t in tweets if t["category"] == category_filter]

    return jsonify({
        "status": "ok",
        "count": len(tweets),
        "fetched_at": fetched_at,
        "tweets": tweets,
    })


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    if not os.environ.get("BEARER_TOKEN", "").strip():
        print(
            "\n[WARNING] BEARER_TOKEN is not set. "
            "The /api/tutorials endpoint will fail unless MOCK_MODE=true.\n"
            "Copy .env.example to .env and add your X API Bearer Token.\n",
            flush=True,
        )

    print(f"Starting server on http://{host}:{port}", flush=True)
    app.run(host=host, port=port, debug=debug)
