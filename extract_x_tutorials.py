"""
extract_x_tutorials.py
-----------------------
Extracts the latest AI tutorial tweets from X (Twitter) using the X API v2
recent search endpoint. Covers tweets posted within the last N hours.

Usage (standalone):
    python extract_x_tutorials.py --max 50 --hours 24 --output pretty
    python extract_x_tutorials.py --output json > results.json

Importable:
    from extract_x_tutorials import extract_tutorials
    data = extract_tutorials(max_results=100, hours_back=24)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEARCH_URL = "https://api.twitter.com/2/tweets/search/recent"

SEARCH_QUERY = (
    '("AI tutorial" OR "#AITutorial" OR "machine learning tutorial" '
    'OR "LLM tutorial" OR "ChatGPT tutorial" OR "deep learning tutorial" '
    'OR "prompt engineering" OR "fine-tuning tutorial" OR "RAG tutorial" '
    'OR "AI guide" OR "generative AI tutorial") lang:en -is:retweet'
)

CATEGORY_KEYWORDS: list[tuple[str, list[str]]] = [
    ("LLM / ChatGPT", ["llm", "large language model", "gpt", "chatgpt", "claude", "gemini", "mistral", "llama"]),
    ("Prompt Engineering", ["prompt engineering", "prompting", "system prompt", "few-shot", "chain of thought"]),
    ("Deep Learning", ["deep learning", "neural network", "pytorch", "tensorflow", "keras", "transformer"]),
    ("Machine Learning", ["machine learning", "ml ", "sklearn", "scikit", "xgboost", "random forest"]),
    ("Generative AI", ["generative ai", "gen ai", "diffusion", "stable diffusion", "midjourney", "dall-e", "image generation"]),
    ("RAG / Retrieval", ["rag", "retrieval augmented", "vector database", "embeddings", "langchain", "llamaindex"]),
    ("Fine-tuning", ["fine-tuning", "fine tuning", "finetuning", "lora", "rlhf", "instruction tuning"]),
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class XAPIError(Exception):
    """Base exception for X API errors."""


class AuthenticationError(XAPIError):
    """Bearer Token is missing or invalid (HTTP 401)."""


class RateLimitError(XAPIError):
    """X API rate limit exceeded (HTTP 429)."""
    def __init__(self, message: str, retry_after: str | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class QueryError(XAPIError):
    """Bad search query or invalid parameters (HTTP 400)."""


class NetworkError(XAPIError):
    """Network-level failure (timeout, connection refused, etc.)."""


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def _get_bearer_token() -> str:
    token = os.environ.get("BEARER_TOKEN", "").strip()
    if not token:
        raise AuthenticationError(
            "BEARER_TOKEN environment variable is not set. "
            "Copy .env.example to .env and add your token."
        )
    return token


def _build_start_time(hours_back: int) -> str:
    dt = datetime.now(timezone.utc) - timedelta(hours=hours_back)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _tag_category(text: str) -> str:
    lower = text.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return category
    return "General AI"


def _build_user_lookup(includes: dict) -> dict[str, dict]:
    users = includes.get("users", [])
    return {u["id"]: u for u in users}


def _build_media_lookup(includes: dict) -> dict[str, dict]:
    media_items = includes.get("media", [])
    return {m["media_key"]: m for m in media_items}


def _normalize_tweet(tweet: dict, user_lookup: dict, media_lookup: dict) -> dict:
    author_id = tweet.get("author_id", "")
    author = user_lookup.get(author_id, {})

    metrics = tweet.get("public_metrics", {})

    # Resolve attached media
    media_urls: list[str] = []
    attachments = tweet.get("attachments", {})
    for media_key in attachments.get("media_keys", []):
        media = media_lookup.get(media_key, {})
        url = media.get("url") or media.get("preview_image_url")
        if url:
            media_urls.append(url)

    username = author.get("username", "unknown")
    tweet_id = tweet.get("id", "")
    tweet_url = f"https://twitter.com/{username}/status/{tweet_id}"

    text = tweet.get("text", "")

    return {
        "id": tweet_id,
        "text": text,
        "author_name": author.get("name", "Unknown"),
        "author_username": username,
        "author_profile_image": author.get("profile_image_url", ""),
        "author_verified": author.get("verified", False),
        "url": tweet_url,
        "created_at": tweet.get("created_at", ""),
        "likes": metrics.get("like_count", 0),
        "retweets": metrics.get("retweet_count", 0),
        "replies": metrics.get("reply_count", 0),
        "impressions": metrics.get("impression_count", 0),
        "media_urls": media_urls,
        "category": _tag_category(text),
    }


def _fetch_page(
    bearer_token: str,
    params: dict,
) -> tuple[list[dict], dict, str | None]:
    """Fetch one page from the X API. Returns (tweets_raw, includes, next_token)."""
    headers = {"Authorization": f"Bearer {bearer_token}"}
    try:
        resp = requests.get(SEARCH_URL, headers=headers, params=params, timeout=15)
    except requests.exceptions.Timeout as exc:
        raise NetworkError("Request to X API timed out after 15 seconds.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise NetworkError(f"Could not connect to X API: {exc}") from exc

    if resp.status_code == 401:
        raise AuthenticationError("X API returned 401 Unauthorized. Check your BEARER_TOKEN.")

    if resp.status_code == 429:
        retry_after = resp.headers.get("x-rate-limit-reset")
        if retry_after:
            # Convert Unix timestamp to ISO string
            try:
                retry_dt = datetime.fromtimestamp(int(retry_after), tz=timezone.utc)
                retry_after_iso = retry_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            except (ValueError, OSError):
                retry_after_iso = retry_after
        else:
            retry_after_iso = None
        raise RateLimitError(
            "X API rate limit exceeded. Try again later.",
            retry_after=retry_after_iso,
        )

    if resp.status_code == 400:
        try:
            detail = resp.json().get("errors", [{}])[0].get("message", resp.text)
        except Exception:
            detail = resp.text
        raise QueryError(f"X API bad request: {detail}")

    if not resp.ok:
        raise XAPIError(f"X API returned unexpected status {resp.status_code}: {resp.text[:200]}")

    body = resp.json()
    tweets_raw: list[dict] = body.get("data", [])
    includes: dict = body.get("includes", {})
    next_token: str | None = body.get("meta", {}).get("next_token")
    return tweets_raw, includes, next_token


def extract_tutorials(
    max_results: int = 100,
    hours_back: int = 24,
) -> dict[str, Any]:
    """
    Fetch AI tutorial tweets from the last `hours_back` hours.

    Returns a dict:
        {
            "tweets": [...],
            "count": int,
            "fetched_at": ISO-8601 string,
            "query": str,
        }

    Raises XAPIError subclasses on failure.
    """
    bearer_token = _get_bearer_token()
    start_time = _build_start_time(hours_back)
    cap = min(max_results, 500)

    base_params: dict[str, Any] = {
        "query": SEARCH_QUERY,
        "max_results": 100,
        "start_time": start_time,
        "tweet.fields": "created_at,public_metrics,author_id,attachments,entities,lang",
        "user.fields": "name,username,profile_image_url,verified",
        "media.fields": "url,preview_image_url,type",
        "expansions": "author_id,attachments.media_keys",
        "sort_order": "relevancy",
    }

    all_tweets_raw: list[dict] = []
    all_includes: dict[str, list] = {"users": [], "media": []}
    params = dict(base_params)

    while True:
        tweets_raw, includes, next_token = _fetch_page(bearer_token, params)
        all_tweets_raw.extend(tweets_raw)
        all_includes["users"].extend(includes.get("users", []))
        all_includes["media"].extend(includes.get("media", []))

        if not next_token or len(all_tweets_raw) >= cap:
            break
        params["pagination_token"] = next_token

    # De-duplicate users and media by ID / media_key
    seen_users: set[str] = set()
    unique_users: list[dict] = []
    for u in all_includes["users"]:
        if u["id"] not in seen_users:
            seen_users.add(u["id"])
            unique_users.append(u)

    seen_media: set[str] = set()
    unique_media: list[dict] = []
    for m in all_includes["media"]:
        if m["media_key"] not in seen_media:
            seen_media.add(m["media_key"])
            unique_media.append(m)

    user_lookup = _build_user_lookup({"users": unique_users})
    media_lookup = _build_media_lookup({"media": unique_media})

    normalized = [
        _normalize_tweet(t, user_lookup, media_lookup)
        for t in all_tweets_raw[:cap]
    ]

    return {
        "tweets": normalized,
        "count": len(normalized),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query": SEARCH_QUERY,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the latest AI tutorial tweets from X (last 24 h by default)."
    )
    parser.add_argument("--max", type=int, default=50, metavar="N",
                        help="Maximum number of tweets to fetch (default: 50, cap: 500)")
    parser.add_argument("--hours", type=int, default=24,
                        help="Look-back window in hours (default: 24)")
    parser.add_argument("--output", choices=["json", "pretty"], default="pretty",
                        help="Output format: json (machine-readable) or pretty (human-readable)")
    args = parser.parse_args()

    try:
        data = extract_tutorials(max_results=args.max, hours_back=args.hours)
    except AuthenticationError as exc:
        print(f"[AUTH ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except RateLimitError as exc:
        msg = str(exc)
        if exc.retry_after:
            msg += f" Retry after: {exc.retry_after}"
        print(f"[RATE LIMIT] {msg}", file=sys.stderr)
        sys.exit(1)
    except XAPIError as exc:
        print(f"[API ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output == "json":
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(f"Fetched {data['count']} tweets  |  as of {data['fetched_at']}\n")
        print("=" * 72)
        for tweet in data["tweets"]:
            print(f"@{tweet['author_username']} ({tweet['author_name']})")
            print(f"Category : {tweet['category']}")
            print(f"Likes    : {tweet['likes']}  Retweets: {tweet['retweets']}  Replies: {tweet['replies']}")
            print(f"URL      : {tweet['url']}")
            print(f"Text     : {tweet['text'][:160]}{'...' if len(tweet['text']) > 160 else ''}")
            print("-" * 72)


if __name__ == "__main__":
    _main()
