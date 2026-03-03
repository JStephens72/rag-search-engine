import os
import types
import mimetypes

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .hybrid_search import HybridSearch
from .search_utils import (
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    SEARCH_MULTIPLIER,
    load_movies,
)

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"

def describe_image(image_path: str, query: str):
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"

    with open(image_path, "rb") as f:
        img = f.read()

    prompt = """Analyze this image and rewrite the text query for better search results.
   
Instructions:
  1. Describe what you see in the image.
  2. Combine visual and textual information.
  3. Generate searchable keywords.
  4. Focu on movie-specific details like actors, scenes, genres, or styles.

"""
    parts = [
        prompt,
        types.Part.from_bytes(data=img, mime_type=mime),
        query.strip(),
    ]

    response = client.models.generate_content(model=model, contents=parts)
    return response
