"""Loads secrets from .env. Missing values are allowed for now - just warned about."""
import os
from dotenv import load_dotenv

load_dotenv()

REQUIRED_KEYS = ["GEMINI_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX", "DATABASE_URL"]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX")
DATABASE_URL = os.getenv("DATABASE_URL")

for _key in REQUIRED_KEYS:
    if not os.getenv(_key):
        print(f"[config] Warning: {_key} is not set in .env")
