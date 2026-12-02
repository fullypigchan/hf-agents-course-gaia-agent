#!/bin/bash
# One-shot runner for macOS: download code, create venv, install deps, run the agent and submit.
# Usage (in Terminal):
#   bash <(curl -fsSL https://raw.githubusercontent.com/fullypigchan/hf-agents-course-gaia-agent/main/run_mac.sh)
set -e

DIR="$HOME/hf-agents-course-gaia-agent"
REPO="https://github.com/fullypigchan/hf-agents-course-gaia-agent"

# 1) Get the code
if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull -q
elif command -v git >/dev/null 2>&1 && git --version >/dev/null 2>&1; then
  git clone -q "$REPO" "$DIR"
else
  mkdir -p "$DIR"
  curl -fsSL "$REPO/archive/refs/heads/main.zip" -o /tmp/gaia-agent.zip
  unzip -oq /tmp/gaia-agent.zip -d /tmp
  cp -R /tmp/hf-agents-course-gaia-agent-main/. "$DIR"/
fi
cd "$DIR"
echo "📁 Code: $DIR"

# 2) Find Python >= 3.10
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "❌ Python 3.10 이상이 필요합니다. https://www.python.org/downloads/macos/ 에서 설치하거나 'brew install python@3.12' 후 다시 실행하세요."
  exit 1
fi
echo "🐍 Using $($PY --version)"

# 3) Virtual environment (separate from your other Python setups)
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
echo "📦 Installing packages (first run takes a few minutes)..."
pip install -q -r requirements.txt

# 4) API key (typed/pasted by you, not stored anywhere)
if [ -z "$OPENAI_API_KEY" ]; then
  read -r -s -p "🔑 OpenAI API key를 붙여넣고 Enter (화면에 표시되지 않음): " OPENAI_API_KEY
  echo
  export OPENAI_API_KEY
fi

# Optional: HF token so attachments can be fetched from the GAIA dataset
if [ -z "$HF_TOKEN" ]; then
  read -r -s -p "🤗 Hugging Face 토큰을 붙여넣고 Enter (없으면 그냥 Enter): " HF_TOKEN
  echo
  if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; fi
fi

# 5) Run + submit
python run.py "$@"
