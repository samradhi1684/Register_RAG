"""Build 100-question MuSiQue sets from musique_dev.json (full answerable dev set, 2417) such that
questions are unique and do not come from the same paragraphs, keeping the original 30.

Two uniqueness rules (a paragraph is identified by title + text):
  supporting : no two questions share a SUPPORTING (gold) paragraph -> no shared sub-question
               chains / answers-by-construction. Distractor paragraphs may repeat.
               Hops exactly 33/33/34.
  any        : no two questions share ANY paragraph (gold or distractor). MuSiQue's 4-hop
               questions reuse paragraphs so heavily that only ~27 4-hop fit; the shortfall is
               filled with 3-hop, then 2-hop.
For each rule, two files:
  musique_100_unique_<rule>.json         all 30 kept; the 70 new questions conflict with nothing.
                                         The only overlaps are pairs already inside the 30.
  musique_100_unique_<rule>_strict.json  fully disjoint: one question of each conflicting pair in
                                         the 30 is dropped, and replaced with new questions.
Selection: scarcest hop first (4 > 3 > 2), min-conflict greedy within a hop; ties prefer questions
from the previous musique_100_sample.json (so existing run results can be reused), then a seeded
(42) random order.
"""
import hashlib
import itertools
import json
import random
from collections import Counter

SEED = 42
A = json.load(open("musique_dev.json", encoding="utf-8"))
S30 = json.load(open("musique_30_sample.json", encoding="utf-8"))
PREV = {q["id"] for q in json.load(open("musique_100_sample.json", encoding="utf-8"))}
TARGET = {"2": 33, "3": 33, "4": 34}
hop = lambda q: q["id"][0]  # noqa: E731


def ph(p):
    return hashlib.sha1((p["title"] + "|" + p["paragraph_text"]).encode("utf-8")).hexdigest()


def build(rule, base):
    # the normalised gold answer counts as a pseudo-paragraph, so answers are unique too
    P = {q["id"]: {ph(p) for p in q["paragraphs"] if rule == "any" or p["is_supporting"]}
                  | {"ANS:" + " ".join(q["answer"].lower().split())} for q in A}
    used = set().union(*(P[q["id"]] for q in base))
    have = Counter(hop(q) for q in base)
    ids = {q["id"] for q in base}
    pool = [q for q in A if q["id"] not in ids]
    random.Random(SEED).shuffle(pool)
    order = {q["id"]: i for i, q in enumerate(pool)}
    users = {}
    for q in pool:
        for p in P[q["id"]]:
            users.setdefault(p, set()).add(q["id"])
    added = []

    def take(h, limit):
        nonlocal used
        cand = {q["id"]: q for q in pool if hop(q) == h and q not in added and not P[q["id"]] & used}
        while have[h] < limit and len(base) + len(added) < 100 and cand:
            best = min(cand, key=lambda i: (len({o for p in P[i] for o in users[p] if o in cand}) - 1,
                                            i not in PREV, order[i]))
            added.append(cand.pop(best))
            used |= P[best]
            have[h] += 1
            cand = {i: c for i, c in cand.items() if not P[i] & used}

    for h in ("4", "3", "2"):
        take(h, TARGET[h])
    for h in ("3", "2"):          # top up if 4-hop ran short (only happens under the 'any' rule)
        take(h, 100)
    return base + added, added, P


def report(name, qs, P, added):
    pairs = [(a["id"], b["id"]) for a, b in itertools.combinations(qs, 2) if P[a["id"]] & P[b["id"]]]
    allp = lambda q: {ph(p) for p in q["paragraphs"]}  # noqa: E731
    any_pairs = sum(bool(allp(a) & allp(b)) for a, b in itertools.combinations(qs, 2))
    sup = lambda q: {ph(p) for p in q["paragraphs"] if p["is_supporting"]}  # noqa: E731
    sup_pairs = sum(bool(sup(a) & sup(b)) for a, b in itertools.combinations(qs, 2))
    print(f"\n{name}: n={len(qs)} hops={dict(sorted(Counter(hop(q) for q in qs).items()))}"
          f"\n   unique ids={len({q['id'] for q in qs})} questions={len({q['question'].strip().lower() for q in qs})}"
          f" answers={len({q['answer'].strip().lower() for q in qs})}"
          f"\n   pairs sharing a supporting paragraph={sup_pairs}  pairs sharing any paragraph={any_pairs}"
          f"\n   unique paragraphs={len(set().union(*map(allp, qs)))} of {sum(len(q['paragraphs']) for q in qs)} slots"
          f"\n   of the 30 kept={sum(q['id'] in {s['id'] for s in S30} for q in qs)}"
          f"  new reused from previous 100-set={sum(q['id'] in PREV for q in added)} of {len(added)}"
          + (f"\n   remaining conflicts (inside the 30): {pairs}" if pairs else ""))


for rule in ("supporting", "any"):
    s, add, P = build(rule, list(S30))
    json.dump(s, open(f"musique_100_unique_{rule}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(f"musique_100_unique_{rule}.json", s, P, add)
    keep = []
    for q in S30:
        if not any(P[q["id"]] & P[k["id"]] for k in keep):
            keep.append(q)
    s, add, P = build(rule, keep)
    json.dump(s, open(f"musique_100_unique_{rule}_strict.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(f"musique_100_unique_{rule}_strict.json", s, P, add)
    print("   dropped from the 30:", [q["id"] for q in S30 if q not in keep])
