
import os
from pathlib import Path

import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"
REQUEST_TIMEOUT_MS = 45000
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def get_gemini_business_insights(context_metrics):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return "ERROR: Gemini API key not found. Check your .env file."

    prompt = f"""
You are an expert Business Intelligence AI Investigator
for ProfitLeak AI.

Analyze these actual retail business statistics:

{context_metrics}

Provide a concise executive report covering:

1. Executive Summary
2. Biggest Profit Leakage Areas
3. Weakest Sub-Categories
4. Discount and Regional Performance
5. Potential Business Risks
6. Five Practical Management Recommendations

Rules:
- Use only the provided statistics.
- Never invent numbers.
- Separate actual findings from possible explanations.
- Do not claim correlation proves causation.
"""

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1)
            )
        )

        last_error = None
        for model in (PRIMARY_MODEL, FALLBACK_MODEL):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=1200
                    )
                )
                if response.text:
                    return response.text
                return "ERROR: Gemini returned an empty response."
            except errors.APIError as error:
                last_error = error
                if getattr(error, "code", None) not in TRANSIENT_STATUS_CODES:
                    return f"ERROR: Gemini analysis failed: {error}"
            except httpx2.TimeoutException as error:
                last_error = error

        if isinstance(last_error, httpx2.TimeoutException):
            return (
                "ERROR: Gemini timed out after trying both models. "
                "Please try again shortly."
            )

        status_code = getattr(last_error, "code", None)
        return (
            "ERROR: Gemini is temporarily unavailable or overloaded. "
            "Both the fast model and fallback model could not complete "
            f"the request (status {status_code}). Please try again shortly."
        )

    except Exception as error:
        return f"ERROR: Gemini analysis failed: {error}"
