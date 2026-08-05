"""Loads secrets from .env locally, or from Streamlit Cloud's Secrets box when deployed."""
import os
from dotenv import load_dotenv

load_dotenv()


def _get(key: str) -> str | None:
    value = os.getenv(key)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(key)
    except Exception:
        return None


REQUIRED_KEYS = ["GEMINI_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX", "DATABASE_URL"]

GEMINI_API_KEY = _get("GEMINI_API_KEY")
PINECONE_API_KEY = _get("PINECONE_API_KEY")
PINECONE_INDEX = _get("PINECONE_INDEX")
DATABASE_URL = _get("DATABASE_URL")
EMBEDDING_MODEL = _get("EMBEDDING_MODEL") or "gemini-embedding-001"

for _key in REQUIRED_KEYS:
    if not globals().get(_key):
        print(f"[config] Warning: {_key} is not set")
