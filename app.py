"""ממשק Streamlit למערכת התקנון."""
import streamlit as st

import db
import vectors
from config import GEMINI_API_KEY

st.set_page_config(page_title="מערכת התקנון", layout="centered")
st.markdown('<div dir="rtl">', unsafe_allow_html=True)
st.title("מערכת התקנון")

(tab_status,) = st.tabs(["מצב המערכת"])

with tab_status:
    try:
        db.init_db()
        db.count_sections()
        st.success("חיבור ל-Neon: ✅")
    except Exception as e:
        st.error(f"חיבור ל-Neon: ❌ ({e})")

    try:
        vectors.count_vectors()
        st.success("חיבור ל-Pinecone: ✅")
    except Exception as e:
        st.error(f"חיבור ל-Pinecone: ❌ ({e})")

    if GEMINI_API_KEY:
        st.success("מפתח Gemini: קיים ✅")
    else:
        st.error("מפתח Gemini: חסר ❌")

st.markdown("</div>", unsafe_allow_html=True)
