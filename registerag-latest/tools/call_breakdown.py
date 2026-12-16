"""Replay an eval from its LLM cache and attribute every LLM request to the pipeline
function that made it.  Usage (same args as `registerrag.run eval`, plus --breakdown-out):
  python tools/call_breakdown.py --breakdown-out out.json eval --data ... --llm-cache <same cache> ...
"""
import inspect
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import registerrag.llm_cache as lc  # noqa: E402

out_path = sys.argv[sys.argv.index("--breakdown-out") + 1]
i = sys.argv.index("--breakdown-out")
del sys.argv[i:i + 2]

per_q = defaultdict(Counter)
current = {"q": None}
_orig = lc.CachedChatClient._create
SKIP = {"_create", "create", "<lambda>", "call", "get_or_call", "wrapper"}


def _create(self, **kw):
    fns = [f.function for f in inspect.stack()[1:12]]
    pipeline = [f for f in inspect.stack()[1:12] if "registerrag" in f.filename.replace("\\", "/")
                and "llm_" not in Path(f.filename).name]
    caller = ".".join(f"{Path(f.filename).stem}:{f.function}" for f in pipeline[:2][::-1]) or fns[0]
    per_q[current["q"]][caller] += 1
    return _orig(self, **kw)


lc.CachedChatClient._create = _create

import logging  # noqa: E402


class QTracker(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        if msg.startswith("[") and "] id=" in msg:
            current["q"] = msg.split("id=")[1].strip()


logging.getLogger("registerrag").addHandler(QTracker())

from registerrag.run import main  # noqa: E402

try:
    main()
finally:
    total = Counter()
    for c in per_q.values():
        total.update(c)
    n = max(1, len([q for q in per_q if q]))
    Path(out_path).write_text(json.dumps({"per_question": {q: dict(c) for q, c in per_q.items()},
                                          "mean_per_question": {k: round(v / n, 2) for k, v in total.most_common()}},
                                         indent=1), encoding="utf-8")
    print("mean LLM requests per question by caller:")
    for k, v in total.most_common():
        print(f"  {v / n:6.2f}  {k}")
