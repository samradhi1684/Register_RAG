"""Development sets for tuning RegisterRAG WITHOUT touching the test set (musique_100_balanced.json).

musique_100_devtune.json : 100 MuSiQue dev questions with no supporting paragraph and no gold
                           answer in common with the test set or with each other
                           (target hops 40/40/20; few disjoint 4-hop chains remain).
hotpot_100_devtune.json  : 100 HotpotQA (distractor, hard) questions from hotpot_500.json,
                           50 bridge + 50 comparison, seeded sample -- a second dataset to make
                           sure fixes are not MuSiQue-specific.
"""
import hashlib
import json
import random
from collections import Counter

SEED = 7   # different seed from the test-set builder
norm = lambda s: " ".join(s.lower().split())  # noqa: E731
ph = lambda p: hashlib.sha1((p["title"] + "|" + p["paragraph_text"]).encode("utf-8")).hexdigest()  # noqa: E731

D = json.load(open("musique_dev.json", encoding="utf-8"))
TEST = json.load(open("musique_100_balanced.json", encoding="utf-8"))
key = lambda q: {ph(p) for p in q["paragraphs"] if p["is_supporting"]} | {"ANS:" + norm(q["answer"])}  # noqa: E731
used = set().union(*map(key, TEST))
test_ids = {q["id"] for q in TEST}
pool = [q for q in D if q["id"] not in test_ids]
random.Random(SEED).shuffle(pool)
target, have, out = {"2": 40, "3": 40, "4": 20}, Counter(), []
for h in ("4", "3", "2"):
    for q in pool:
        if q["id"][0] == h and have[h] < target[h] and not key(q) & used:
            out.append(q)
            used |= key(q)
            have[h] += 1
short = 100 - len(out)
for q in pool:                      # top up with 3-hop then 2-hop if 4-hop ran short
    if short <= 0:
        break
    if q["id"][0] in "32" and q not in out and not key(q) & used:
        out.append(q)
        used |= key(q)
        short -= 1
json.dump(out, open("musique_100_devtune.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("musique_100_devtune.json", len(out), dict(sorted(Counter(q["id"][0] for q in out).items())),
      "overlap with test ids:", len({q["id"] for q in out} & test_ids))

H = json.load(open("registerrag_clean/registerrag/qa-pairs/hotpot_500.json", encoding="utf-8"))
rng = random.Random(SEED)
br = [q for q in H if q["type"] == "bridge"]
cp = [q for q in H if q["type"] == "comparison"]
hs = rng.sample(br, 50) + rng.sample(cp, 50)
json.dump(hs, open("hotpot_100_devtune.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("hotpot_100_devtune.json", len(hs), Counter(q["type"] for q in hs))
