"""Replay given questions through the real pipeline (cached LLM) and log every extraction call's raw
result and every validity-check decision. Usage: python replay_ext.py <logfile> <run.py args...>"""
import sys, json, functools
LOG = open(sys.argv[1], "w", encoding="utf-8"); sys.argv = [sys.argv[0]] + sys.argv[2:]
sys.path.insert(0, "C:/workspace/phase-1/registerrag_clean")
from registerrag.pipeline import register as R
M = R.RegisterManager
cur = {"q": "", "req": ""}

_add = M.add
def add(self, requirement, candidates, *a, **k):
    cur["req"] = f"{requirement.id}: {requirement.information_need} (type {requirement.expected_answer_type})"
    sup = [c for c in candidates if c.verification == "SUPPORT"]
    LOG.write(f"\n## {self._question[:90]}\n### {cur['req']}\n")
    for i, c in enumerate(sup[:5], 1):
        LOG.write(f"  top{i} [{c.unit.document_title}] {c.unit.text[:150]}\n")
    e = _add(self, requirement, candidates, *a, **k)
    LOG.write(f"  => binding {e.binding!r} status {e.status}\n"); LOG.flush()
    return e
M.add = add

_j = M._llm_extract_joint
def joint(self, cands, requirement, *a, **k):
    out = _j(self, cands, requirement, *a, **k)
    LOG.write(f"  joint(top {len(cands)}) -> {out!r}\n"); return out
M._llm_extract_joint = joint

_x = M._llm_extract
def ext(self, version, unit, requirement, *a, **k):
    out = _x(self, version, unit, requirement, *a, **k)
    LOG.write(f"  single {version} [{unit.unit_id[-12:]}] -> {out!r}\n"); return out
M._llm_extract = ext

_v = M.is_valid_binding.__func__
def valid(cls, binding, expected_type="", current_bindings=None, subject="", max_words=12):
    ok = _v(cls, binding, expected_type, current_bindings, subject, max_words)
    if binding:
        LOG.write(f"  valid({binding!r}, type={expected_type}, subject={subject!r}) -> {ok}\n")
    return ok
M.is_valid_binding = classmethod(valid)

_s = M.set_question
def setq(self, q):
    self._question = q; return _s(self, q)
M.set_question = setq

from registerrag.run import main
main()
