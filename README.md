# HF Agents Course – Unit 4 GAIA Agent

Final-assignment agent for the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) (Unit 4).

- **Framework:** [smolagents](https://github.com/huggingface/smolagents) `CodeAgent`
- **Model:** OpenAI `gpt-4.1` by default via LiteLLM (`MODEL_ID` to override; Gemini / HF Inference also supported)
- **Tools:** DuckDuckGo web search, webpage reader, Wikipedia search/page, YouTube transcript,
  task-file download, text/Excel reader, Whisper (faster-whisper) audio transcription, image input

## Run (macOS one-liner)

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/fullypigchan/hf-agents-course-gaia-agent/main/run_mac.sh) --redo
```

## Run (manual)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Windows (PowerShell): $env:OPENAI_API_KEY="sk-..."
export OPENAI_API_KEY="sk-..."

python run.py              # answer the 20 questions and submit
python run.py --no-submit  # answer only (saved to answers.json)
python run.py --submit-only
python run.py --retry-empty
python run.py --redo       # ignore cache, answer everything again
```

Answers are cached in `answers.json`, so a re-run only works on missing answers.

Optional: if the course API has no attachment for a task, the agent falls back to the gated
[GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) when `HF_TOKEN` is set
and you have accepted the dataset terms.

Submission goes to `https://agents-course-unit4-scoring.hf.space/submit` with
`HF_USERNAME` (default `pigchan`) and this repository as `agent_code`.
