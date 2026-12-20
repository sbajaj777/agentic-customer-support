"""Streamlit Community Cloud entry point for the isolated synthetic demo."""

import os
import runpy
from pathlib import Path

os.environ.update(
    SUPPORT_EMBEDDED="1",
    SUPPORT_ISOLATED_DEMO="1",
    LLM_PROVIDER="",
    RETRIEVAL_MODE="bm25",
)

runpy.run_path(str(Path(__file__).with_name("app.py")))
