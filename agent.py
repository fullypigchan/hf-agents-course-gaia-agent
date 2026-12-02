"""GAIA level-1 agent for the Hugging Face Agents Course (Unit 4).

smolagents CodeAgent + tools for web search, web pages, Wikipedia,
YouTube transcripts, task files (text / Excel / audio / images).
"""
import os
import re
import tempfile
import time

import requests
import pandas as pd
from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    VisitWebpageTool,
    LiteLLMModel,
    InferenceClientModel,
    tool,
)

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
WIKI_HEADERS = {"User-Agent": "hf-agents-course-gaia-agent/1.0 (https://github.com/fullypigchan/hf-agents-course-gaia-agent)"}


def _wiki_api(params: dict) -> dict:
    """Calls the English Wikipedia API with retries on rate limiting."""
    for attempt in range(4):
        r = requests.get("https://en.wikipedia.org/w/api.php", params={**params, "format": "json"},
                         headers=WIKI_HEADERS, timeout=30)
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Wikipedia API rate limited, try again later or use web_search.")


# =====================================================================
# Tools
# =====================================================================

@tool
def download_task_file(task_id: str, file_name: str) -> str:
    """Downloads the file attached to a GAIA task and returns the local path.

    Args:
        task_id: The task_id of the question.
        file_name: The original file name (used to keep the right extension).
    """
    url = f"{DEFAULT_API_URL}/files/{task_id}"
    r = requests.get(url, timeout=60)
    if r.status_code == 404 and os.getenv("HF_TOKEN"):
        # The course API sometimes has no file; fall back to the (gated) GAIA dataset.
        # Requires accepting the terms at https://huggingface.co/datasets/gaia-benchmark/GAIA
        gaia_url = (
            "https://huggingface.co/datasets/gaia-benchmark/GAIA/resolve/main/"
            f"2023/validation/{os.path.basename(file_name)}"
        )
        r = requests.get(gaia_url, headers={"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}, timeout=60)
    if r.status_code == 404:
        raise FileNotFoundError(
            "Attachment not available from the course API. Set HF_TOKEN (with access to "
            "gaia-benchmark/GAIA) so the file can be downloaded from the GAIA dataset."
        )
    r.raise_for_status()
    suffix = os.path.splitext(file_name)[1] or ""
    path = os.path.join(tempfile.gettempdir(), f"{task_id}{suffix}")
    with open(path, "wb") as f:
        f.write(r.content)
    return path


@tool
def read_text_file(path: str) -> str:
    """Reads a text-like file (e.g. .py, .txt, .csv, .json, .md) and returns its content.

    Args:
        path: Local path of the file.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()[:20000]


@tool
def read_excel_file(path: str) -> str:
    """Reads every sheet of an Excel file and returns it as CSV text.

    Args:
        path: Local path of the .xlsx/.xls file.
    """
    sheets = pd.read_excel(path, sheet_name=None)
    parts = []
    for name, df in sheets.items():
        parts.append(f"### Sheet: {name}\n{df.to_csv(index=False)}")
    return "\n\n".join(parts)[:20000]


_whisper_model = None


@tool
def transcribe_audio(path: str) -> str:
    """Transcribes speech in an audio file (mp3, wav, ...) to text.

    Args:
        path: Local path of the audio file.
    """
    global _whisper_model
    from faster_whisper import WhisperModel

    if _whisper_model is None:
        _whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = _whisper_model.transcribe(path)
    return " ".join(s.text.strip() for s in segments)


@tool
def youtube_transcript(url: str) -> str:
    """Returns the transcript (captions) of a YouTube video, if available.

    Args:
        url: Full YouTube video URL.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if not m:
        return "Could not parse video id."
    vid = m.group(1)
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(vid)
        return " ".join(s.text for s in fetched)[:20000]
    except Exception as e:  # noqa: BLE001
        return f"Transcript unavailable: {e}"


@tool
def wikipedia_page(title: str) -> str:
    """Returns the plain text of an English Wikipedia article (current version), including tables as text.

    Args:
        title: Exact or approximate article title, e.g. "Mercedes Sosa".
    """
    s = _wiki_api({"action": "query", "list": "search", "srsearch": title, "srlimit": 1})
    hits = s.get("query", {}).get("search", [])
    if not hits:
        return "No article found."
    real_title = hits[0]["title"]
    p = _wiki_api({"action": "parse", "page": real_title, "prop": "wikitext", "redirects": 1})
    text = p.get("parse", {}).get("wikitext", {}).get("*", "")
    return f"# {real_title}\n\n{text[:40000]}"


@tool
def wikipedia_search(query: str) -> str:
    """Searches English Wikipedia and returns the top article titles with snippets.

    Args:
        query: Search query.
    """
    s = _wiki_api({"action": "query", "list": "search", "srsearch": query, "srlimit": 8})
    out = []
    for h in s.get("query", {}).get("search", []):
        snippet = re.sub(r"<.*?>", "", h.get("snippet", ""))
        out.append(f"- {h['title']}: {snippet}")
    return "\n".join(out) or "No results."


# =====================================================================
# Agent
# =====================================================================

SYSTEM_HINT = """You are a general AI assistant solving a GAIA benchmark question.
Answers are graded by EXACT MATCH, so correctness AND format both matter.

How to work:
1. Plan first: list the facts you need and where to find them.
2. Never guess. Every fact in your answer must come from a source you actually opened in this run
   (visit_webpage on the exact page, wikipedia_page, a downloaded file, a transcript).
   Search snippets alone are not enough: open the page and read the relevant part.
3. If the question names a specific document/page (a textbook section, an article, a paper),
   find and open that exact page, then quote the line that contains the answer in your reasoning.
4. For classification questions, go through EVERY item one by one and justify each decision
   before building the final list.
5. If a required file cannot be downloaded, say so in your reasoning but still try other sources.
6. Before final_answer, re-read the question and check: units, ordering, rounding, separators,
   singular/plural and capitalization requested.

Final answer format (call final_answer with ONLY the answer, nothing else):
- a number: digits only, no thousands separators, no units unless asked;
- a string: as few words as possible, no articles; keep the original spelling and capitalization
  used by the source (e.g. a quoted word keeps its capital letter);
- a list: follow exactly the format shown in the question (e.g. "Pitcher Before, Pitcher After"
  means "Name, Name" with a space after the comma); if no format is shown, use ", " between items.
Never include "FINAL ANSWER", explanations or surrounding quotes."""


def build_model():
    model_id = os.getenv("MODEL_ID")
    if os.getenv("OPENAI_API_KEY"):
        return LiteLLMModel(
            model_id=model_id or "gpt-4.1",
            api_key=os.getenv("OPENAI_API_KEY"),
            num_retries=5,
        )
    if os.getenv("GEMINI_API_KEY"):
        return LiteLLMModel(
            model_id=model_id or "gemini/gemini-2.5-flash",
            api_key=os.getenv("GEMINI_API_KEY"),
            num_retries=5,
        )
    return InferenceClientModel(
        model_id=model_id or "Qwen/Qwen2.5-Coder-32B-Instruct",
        token=os.getenv("HF_TOKEN"),
    )


class GaiaAgent:
    def __init__(self):
        self.agent = CodeAgent(
            tools=[
                DuckDuckGoSearchTool(),
                VisitWebpageTool(),
                wikipedia_search,
                wikipedia_page,
                youtube_transcript,
                download_task_file,
                read_text_file,
                read_excel_file,
                transcribe_audio,
            ],
            model=build_model(),
            additional_authorized_imports=[
                "pandas", "numpy", "re", "json", "math", "datetime",
                "collections", "itertools", "statistics", "unicodedata", "openpyxl",
            ],
            max_steps=15,
            verbosity_level=1,
        )
        print("GaiaAgent initialized.")

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        task = f"{SYSTEM_HINT}\n\nQuestion:\n{question}"
        images = None
        if file_name:
            task += (
                f"\n\nThis question has an attached file named '{file_name}'. "
                f"Use download_task_file(task_id='{task_id}', file_name='{file_name}') to get it."
            )
            if file_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                try:
                    from PIL import Image

                    path = download_task_file(task_id=task_id, file_name=file_name)
                    images = [Image.open(path).convert("RGB")]
                    task += "\nThe image is also attached to this message so you can look at it directly."
                except Exception as e:  # noqa: BLE001
                    print(f"Could not load image: {e}")
        result = self.agent.run(task, images=images) if images else self.agent.run(task)
        return clean_answer(str(result))


def clean_answer(ans: str) -> str:
    ans = ans.strip()
    ans = re.sub(r"(?i)^final answer\s*[:\-]?\s*", "", ans)
    return ans.strip().strip('"').strip()
