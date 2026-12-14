"""Exact (integer-programming) selection of a 100-question MuSiQue set from musique_dev.json with
hops 2/3/4 = 34/33/33 and no overlap between any two questions:
  - no shared SUPPORTING paragraph (title + text), so no shared sub-question chains
  - no shared gold answer (normalised)
  - ids / question texts unique
Under this rule the dev set holds at most 33 mutually disjoint 4-hop questions (verified with the
same solver), so 33 is the 4-hop maximum.  (If no paragraph at all may repeat, distractors
included, the 4-hop maximum drops to 32, so 34/33/33 is impossible under that rule.)

Objective: keep as many of the original 30 as possible (weight 100), then questions from the
previous musique_100_sample.json (weight 10, so existing results can be reused), then a seeded
random tie-break.  Output: musique_100_balanced.json
"""
import hashlib
import itertools
import json
import random
import sys
from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

SEED = 42
TARGET = {"2": 34, "3": 33, "4": 33}
D = json.load(open("musique_dev.json", encoding="utf-8"))
S30 = {q["id"] for q in json.load(open("musique_30_sample.json", encoding="utf-8"))}
PREV = {q["id"] for q in json.load(open("musique_100_sample.json", encoding="utf-8"))}


def ph(p):
    return hashlib.sha1((p["title"] + "|" + p["paragraph_text"]).encode("utf-8")).hexdigest()


norm = lambda s: " ".join(s.lower().split())  # noqa: E731
P = {q["id"]: {ph(p) for p in q["paragraphs"] if p["is_supporting"]} | {"ANS:" + norm(q["answer"])} for q in D}
# drop exact duplicate question texts (keep first) -- none expected in MuSiQue dev
seen, Q = set(), []
for q in D:
    if norm(q["question"]) not in seen:
        seen.add(norm(q["question"]))
        Q.append(q)
ids = [q["id"] for q in Q]
rng = random.Random(SEED)
w = np.array([(100 if i in S30 else 10 if i in PREV else 0) + rng.random() * 0.01 for i in ids])

keys = sorted({k for i in ids for k in P[i]})
ki = {k: n for n, k in enumerate(keys)}
A = lil_matrix((len(keys) + 3, len(ids)))
for j, i in enumerate(ids):
    for k in P[i]:
        A[ki[k], j] = 1
lo, hi = [0] * len(keys), [1] * len(keys)
for r, h in enumerate("234"):
    for j, i in enumerate(ids):
        if i[0] == h:
            A[len(keys) + r, j] = 1
    lo.append(TARGET[h])
    hi.append(TARGET[h])
res = milp(-w, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(len(ids)),
           bounds=Bounds(0, 1), options={"time_limit": 600})
if res.x is None:
    sys.exit(f"infeasible: {res.message}")
pick = {ids[j] for j in range(len(ids)) if res.x[j] > 0.5}
out = [q for q in Q if q["id"] in pick]
out.sort(key=lambda q: (q["id"] not in S30, q["id"][0], q["id"]))   # the kept 30 first, then by hop
json.dump(out, open("musique_100_balanced.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

sup = lambda q: {ph(p) for p in q["paragraphs"] if p["is_supporting"]}  # noqa: E731
allp = lambda q: {ph(p) for p in q["paragraphs"]}  # noqa: E731
print("status:", res.message)
print("n", len(out), "hops", dict(sorted(Counter(q["id"][0] for q in out).items())),
      "subtypes", dict(sorted(Counter(q["id"].split("__")[0] for q in out).items())))
print("unique ids", len({q["id"] for q in out}), "questions", len({norm(q["question"]) for q in out}),
      "answers", len({norm(q["answer"]) for q in out}))
print("pairs sharing a supporting paragraph", sum(bool(sup(a) & sup(b)) for a, b in itertools.combinations(out, 2)),
      "| pairs sharing any (incl. distractor) paragraph", sum(bool(allp(a) & allp(b)) for a, b in itertools.combinations(out, 2)))
print("unique paragraphs", len(set().union(*map(allp, out))), "of", sum(len(q["paragraphs"]) for q in out))
print("of the original 30 kept", len(pick & S30), "| from previous 100-set", len(pick & PREV),
      "| dropped from the 30:", sorted(S30 - pick))
