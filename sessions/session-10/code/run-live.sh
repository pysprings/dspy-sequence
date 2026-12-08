#!/bin/sh
# Run the three Session 10 scripts that need the network, and keep their output.
#
#   usage.py    real calls, so that the model reports its tokens
#   stream.py   real calls, so that the reply arrives in pieces
#   trace.py    real calls, and the mlflow package
#
# The other three scripts (inspect-history.py, callback.py, observe-search.py)
# replay Session 9's calls from the DSPy cache and need no network.
#
# Run it from this directory with OPENROUTER_API_KEY set. The whole run makes
# about 100 model calls and costs about 3 cents. Every run gives new samples,
# so the numbers differ from the ones in the deck.
set -e
cd "$(dirname "$0")"
PYTHON=../../../.venv/bin/python
mkdir -p state
for script in usage stream; do
    echo "== $script.py"
    "$PYTHON" "$script.py" 2>&1 | tee "state/$script-output.txt"
done
echo "== trace.py"
"$PYTHON" -c "import mlflow" 2>/dev/null || uv pip install --python "$PYTHON" mlflow
"$PYTHON" trace.py 2>&1 | tee state/trace-output.txt
