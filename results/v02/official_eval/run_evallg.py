"""Run LgEval's src/evallg.py under `python -I` (PYTHONPATH is ignored there),
adding only the lgeval parent dir and its two pure-python deps to sys.path."""
import os, runpy, sys
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [S, os.path.join(S, "pydeps")]
script = os.path.join(S, "lgeval", "src", "evallg.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
