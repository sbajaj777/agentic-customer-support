"""Streamlit Community Cloud entry point for the isolated synthetic demo."""

import os
import runpy
from collections.abc import Mapping
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:
    groq_secret = st.secrets.get("groq", {})
except StreamlitSecretNotFoundError:
    groq_secret = {}
if not isinstance(groq_secret, Mapping):
    groq_secret = {}
groq_key = str(groq_secret.get("api_key", "")).strip()
groq_enabled = groq_secret.get("enabled") is True and bool(groq_key)
os.environ.update(
    SUPPORT_EMBEDDED="1",
    SUPPORT_ISOLATED_DEMO="1",
    SUPPORT_HOSTED="1",
    LLM_PROVIDER="groq" if groq_enabled else "",
    LLM_MODEL="openai/gpt-oss-20b",
    RETRIEVAL_MODE="bm25",
)
if groq_enabled:
    os.environ["GROQ_API_KEY"] = groq_key

runpy.run_path(str(Path(__file__).with_name("app.py")))
