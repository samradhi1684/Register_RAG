"""Verify question -> paragraph -> sentence id integrity.

Usage: python verify_sentence_ids.py <sentences.json> [source_sample.json]
"""
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
src_path = Path(sys.argv[2] if len(sys.argv) > 2 else "musique_30_sample.json")
out = json.loads(out_path.read_text(encoding="utf-8"))
src = json.loads(src_path.read_text(encoding="utf-8"))
flat_path = out_path.with_name(out_path.stem + "_flat.jsonl")
flat = [json.loads(l) for l in flat_path.read_text(encoding="utf-8").splitlines() if l.strip()]

errors = []
seen_sids = set()
nested_sids = []

if [q["id"] for q in out] != [q["id"] for q in src]:
    errors.append("question ids/order differ from source")

for q, sq in zip(out, src):
    qid = q["id"]
    for k in sq:
        if k != "paragraphs" and q.get(k) != sq[k]:
            errors.append(f"{qid}: field '{k}' changed")
    if len(q["paragraphs"]) != len(sq["paragraphs"]):
        errors.append(f"{qid}: paragraph count differs")
    for p, sp in zip(q["paragraphs"], sq["paragraphs"]):
        pid = f"{qid}__p{sp['idx']}"
        if p["paragraph_id"] != pid or p["question_id"] != qid:
            errors.append(f"{pid}: bad paragraph_id/question_id")
        if p["paragraph_text"] != sp["paragraph_text"]:
            errors.append(f"{pid}: paragraph_text changed")
        if not p["sentences"]:
            errors.append(f"{pid}: no sentences")
        for i, s in enumerate(p["sentences"]):
            sid = f"{pid}__s{i}"
            if s["sentence_id"] != sid or s["sentence_idx"] != i:
                errors.append(f"{sid}: bad sentence_id/idx ({s['sentence_id']}, {s['sentence_idx']})")
            if s["paragraph_id"] != pid or s["question_id"] != qid:
                errors.append(f"{sid}: bad parent ids")
            if sid in seen_sids:
                errors.append(f"{sid}: duplicate")
            seen_sids.add(sid)
            nested_sids.append(sid)

if [r["sentence_id"] for r in flat] != nested_sids:
    errors.append("flat jsonl sentence ids do not match nested file")

print(f"{len(out)} questions, {sum(len(q['paragraphs']) for q in out)} paragraphs, "
      f"{len(nested_sids)} sentences, {len(flat)} flat rows")
print("OK: all ids consistent" if not errors else f"{len(errors)} ERRORS:\n" + "\n".join(errors[:50]))
sys.exit(1 if errors else 0)
