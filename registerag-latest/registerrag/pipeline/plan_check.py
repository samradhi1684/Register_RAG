"""
Plan check (Config.plan_check_enabled): validate the planner's steps before any retrieval
runs, and ask the planner once more if the plan breaks a rule.

Rules (deterministic, no LLM):
  entity      every name the question writes (quoted titles, capitalised multi-word names,
              capitalised single words of >= 4 letters that are not sentence-initial) appears
              unchanged in some step. Catches "Daihatsu Boon" -> "Daihatsu Brio",
              "Birds of a Feather" -> "Birds of Feather", a dropped "Williamsburg".
  placeholder a step that depends on Rk writes [Rk] in its text, and a step that writes Rk
              depends on it. Catches "What body of water is by the city where Erwin Speckler
              died?" (depends on R1 but never says [R1], so R1's answer never reaches the
              reranker or the extraction prompt).
  merged      a step that describes an entity it does not name ("the city where X died",
              "the airport that includes Lion Air"): that description is a hop of its own.
              Also: fewer steps than plan_check_min_steps (MuSiQue: every question has >= 2
              hops), which catches a whole question turned into one step.

On failure, one more planner call gets the question, the plan it returned and the list of
problems, and is asked for a corrected plan in the same JSON. The corrected plan is used only
if it has fewer problems; otherwise the first plan stands. Up to plan_check_max_retries rounds.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata

from registerrag.config import Config
from registerrag.llm_client import call_llm, parse_json_response
from registerrag.models import Requirement

logger = logging.getLogger(__name__)

# ── Names written in the question ─────────────────────────────────────────────

_QUOTED = re.compile(r"[\"“”]([^\"“”]{2,80})[\"“”]|(?<![\w])'([^']{3,80})'(?![\w])")
# A capitalised word: letters/digits, may contain - . ' & (Graft-De, K-Doe, U.S., D'Arcy)
_CAP = r"(?:[A-Z][\w\-–.'’&]*|\d[\w\-–.]*)"
# Lower-case words allowed inside a name ("Birds of a Feather", "The Bag or the Bat")
_JOIN = r"(?:of|the|a|an|and|or|de|del|la|le|du|von|van|da|di|in|on|for|to|at|y|el|al|'s|’s)"
_NAME = re.compile(rf"{_CAP}(?:\s+(?:{_JOIN}\s+)*{_CAP})*")
# Capitalised words that are not names on their own
_STOP = {
    "what", "who", "whom", "whose", "which", "when", "where", "why", "how", "is", "was", "are",
    "were", "do", "does", "did", "the", "a", "an", "in", "on", "of", "and", "or", "name", "along",
    "besides", "despite", "after", "before", "during", "since", "until", "as", "at", "by", "for",
    "from", "with", "to", "this", "that", "these", "those", "it", "its", "he", "she", "they", "his",
    "her", "their", "i", "you", "we", "has", "have", "had", "can", "could", "would", "should",
    "will", "may", "might", "according", "between", "among", "other", "first", "last", "new",
}
_TRAIL = " .,;:!?'’\"“”()"


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))      # Beyoncé == Beyonce
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)                  # quote marks, not apostrophes
    s = re.sub(r"[\"()\[\],;:!?]", " ", s)
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\.(?=\s|$)", " ", s)          # "U.S." / "If..." -> no trailing dots
    return " " + " ".join(s.split()) + " "


def question_names(question: str) -> list[str]:
    """Names the question writes, longest first, each once."""
    q = " ".join((question or "").split())
    names: list[str] = []
    for m in _QUOTED.finditer(q):
        names.append((m.group(1) or m.group(2)).strip(_TRAIL))
    for m in _NAME.finditer(q):
        span = m.group(0).strip(_TRAIL)
        words = span.split()
        # drop leading stop words ("What Daihatsu Boon" -> "Daihatsu Boon", "The" kept inside)
        while words and words[0].lower().strip(_TRAIL) in _STOP:
            words = words[1:]
        while words and words[-1].lower().strip(_TRAIL) in _STOP | {"'s", "’s"}:
            words = words[:-1]
        if not words:
            continue
        span = " ".join(words).strip(_TRAIL)
        if len(words) == 1:
            w = words[0].strip(_TRAIL)
            start = m.start() == 0 or q[:m.start()].rstrip().endswith((".", "?", "!"))
            if len(w) < 4 or w.lower() in _STOP or (start and q[m.start():].startswith(w)):
                continue
        names.append(span)
    out, seen = [], set()
    for n in sorted(names, key=len, reverse=True):
        k = _norm(n)
        if len(k.strip()) < 3 or k in seen or any(k in s for s in seen):
            continue                     # a shorter name inside a longer one is covered by it
        seen.add(k)
        out.append(n)
    return out


# ── Steps that describe an entity without naming it ───────────────────────────

# An entity described (not named) as the OBJECT of a preposition inside the step:
#   "What body of water is by the city where Erwin Speckler died?"
#   "What is the largest city in the state where [R1] is from?"
#   "... the eastern coast of a continent where the birthplace of X is found"
# That entity is an intermediate hop. A description that is the step's own target is fine:
#   "What is the state where Main Street Station is located?"  (asks for the state)
#   "What is the name of the airport that includes Lion Air?"  ("name of" = the target)
_PREP = r"(?:of|in|by|for|from|at|on|to|near|with|into|across|through|than|about|between|within|under)"
_DESC_IN_PREP = re.compile(
    rf"\b(?P<prep>{_PREP})\s+(?:the|a|an|that|this)\s+(?:[\w\-]+\s+){{0,3}}?"
    r"(?P<noun>[a-z][\w\-]+)\s+(?P<rel>where|that|which|whose|whom|who)\s+(?!is\s+called\b)",
    re.I)
_TARGET_OF = re.compile(r"\b(?:name|title|names|titles|called)\s+of\s*$", re.I)


def unnamed_descriptions(need: str) -> list[str]:
    """Descriptions of an unnamed intermediate entity inside a step."""
    out = []
    for m in _DESC_IN_PREP.finditer(need):
        if m.group("prep").lower() == "of" and _TARGET_OF.search(need[:m.end("prep")]):
            continue                                  # "the name of the airport that …"
        out.append(need[m.start():m.end()].strip())
    return out


# ── The check ─────────────────────────────────────────────────────────────────

def check_plan(question: str, reqs: list[Requirement], config: Config | None = None) -> list[dict]:
    """-> problems, each {"rule": entity|placeholder|merged, "step": id or "", "detail": str}."""
    problems: list[dict] = []
    if not reqs:
        return [{"rule": "merged", "step": "", "detail": "the plan has no steps"}]
    texts = {r.id: r.information_need for r in reqs}
    all_text = _norm(" ".join(texts.values()))

    rules = set(getattr(config, "plan_check_rules", None) or ("entity", "placeholder", "merged", "connected"))

    if "entity" in rules:
        for name in question_names(question):
            if _norm(name) not in all_text:
                problems.append({"rule": "entity", "step": "",
                                 "detail": f'the name "{name}" from the question is not written '
                                           f"exactly in any step"})

    if "placeholder" in rules:
        ids = [r.id for r in reqs]
        for r in reqs:
            for d in r.depends_on:
                if not re.search(r"\b" + re.escape(d) + r"\b", r.information_need):
                    problems.append({"rule": "placeholder", "step": r.id,
                                     "detail": f"{r.id} depends on {d} but does not write [{d}] "
                                               f"where {d}'s answer goes"})
            for other in ids:
                if other != r.id and other not in r.depends_on and \
                        re.search(r"\[" + re.escape(other) + r"\]", r.information_need):
                    problems.append({"rule": "placeholder", "step": r.id,
                                     "detail": f"{r.id} writes [{other}] but does not list "
                                               f"{other} in depends_on"})

    if "merged" in rules:
        min_steps = int(getattr(config, "plan_check_min_steps", 0) or 0)
        if min_steps and len(reqs) < min_steps:
            problems.append({"rule": "merged", "step": "",
                             "detail": f"the plan has {len(reqs)} step(s); this question needs at "
                                       f"least {min_steps}: find each unnamed entity in its own step"})
        for r in reqs:
            for desc in unnamed_descriptions(r.information_need):
                problems.append({"rule": "merged", "step": r.id,
                                 "detail": f'{r.id} describes an entity without naming it '
                                           f'("{desc} …"); find that entity in its own step and '
                                           f"refer to it with [Rk]"})

    if "connected" in rules and len(reqs) > 1:
        used = {d for r in reqs for d in r.depends_on}
        finals = [r.id for r in reqs if r.id not in used]
        if len(finals) > 1:
            problems.append({"rule": "connected", "step": "",
                             "detail": f"the answers of {', '.join(finals[:-1])} are not used by any "
                                       f"later step; every step except the last must feed a later "
                                       f"step, and the last step finds the answer"})
        # any word (>= 4 letters) of a question name counts: "India's highest honor" names India
        words = {w for n in question_names(question) for w in _norm(n).split()
                 if len(w) >= 4 and w not in _STOP}
        for r in reqs:
            t = _norm(r.information_need)
            if not r.depends_on and words and not any(f" {w} " in t for w in words):
                problems.append({"rule": "connected", "step": r.id,
                                 "detail": f"{r.id} names no entity from the question and uses no "
                                           f"earlier step, so it cannot be searched"})
    return problems


# ── Corrected plan ────────────────────────────────────────────────────────────

# A fresh request (not a follow-up turn: the 7B planner answered follow-ups by repeating its
# plan). The system prompt is the planner's own with the inside-out rules and examples on.
_FIX = """Question: {question}

A plan was written for this question and REJECTED:
{plan}

Why it was rejected:
{problems}

Write a NEW plan for the question that fixes every problem:
- Copy every name from the question exactly as the question writes it.
- Unfold the question from the inside out. Every entity the question describes without
  naming it ("the series X is part of", "the city where Y died", "the company that built Z")
  is found by its OWN step, and later steps use that answer as [Rk].
- Each step asks ONE relation about ONE entity: a name from the question or [Rk].
- A step that uses an earlier answer writes [Rk] in its text and lists Rk in depends_on.
- Every step except the last is used by a later step; the last step finds the answer.

Return ONLY JSON in the planner format."""


def fix_messages(question: str, reqs: list[Requirement], problems: list[dict], config: Config) -> list[dict]:
    """Messages for one correction request (used by fix_plan; exposed for testing)."""
    import dataclasses
    from registerrag.pipeline.compiler import _system_prompt
    nested = dataclasses.replace(config, planner_nested_rules_enabled=True)
    plan = "\n".join(f"  {r.id}: {r.information_need}"
                     + (f"   (depends_on: {', '.join(r.depends_on)})" if r.depends_on else "")
                     for r in reqs) or "  (no steps)"
    return [
        {"role": "system", "content": _system_prompt(nested)},
        {"role": "user", "content": _FIX.format(
            question=question, plan=plan,
            problems="\n".join(f"- {p['detail']}" for p in problems))},
    ]


def fix_plan(question: str, reqs: list[Requirement], config: Config) -> tuple[list[Requirement], int, dict]:
    """
    Check the plan; on problems ask the planner for a corrected one (up to
    plan_check_max_retries rounds), keep whichever has fewer problems.
    -> (requirements to run, llm calls, record for the trace / results).
    """
    from registerrag.pipeline.compiler import _parse_requirements, collapse_title_steps
    problems = check_plan(question, reqs, config)
    record = {"first_plan": [r.information_need for r in reqs],
              "first_problems": [p["detail"] for p in problems],
              "rules_failed": sorted({p["rule"] for p in problems}),
              "rounds": 0, "used": "first", "final_problems": [p["detail"] for p in problems]}
    if not problems:
        return reqs, 0, record

    calls = 0
    best, best_problems = reqs, problems
    for _ in range(max(1, int(getattr(config, "plan_check_max_retries", 1)))):
        record["rounds"] += 1
        text, c = call_llm(fix_messages(question, best, best_problems, config), config,
                           json_mode=True, max_tokens=512)
        calls += c
        parsed = parse_json_response(text) or {}
        new = _parse_requirements(parsed.get("requirements", [])) if isinstance(
            parsed.get("requirements"), list) else []
        if new and getattr(config, "title_step_collapse_enabled", True):
            new = collapse_title_steps(new)
        if new and getattr(config, "planner_identity_collapse_enabled", False):
            new = collapse_title_steps(new, question, identity=True, title=False)
        if not new:
            break
        new_problems = check_plan(question, new, config)
        logger.info("Plan check: %d problem(s) -> corrected plan with %d: %s",
                    len(best_problems), len(new_problems), [r.information_need for r in new])
        if len(new_problems) < len(best_problems):
            best, best_problems = new, new_problems
            record["used"] = "corrected"
            record["corrected_plan"] = [r.information_need for r in new]
        if not best_problems:
            break
    record["final_problems"] = [p["detail"] for p in best_problems]
    return best, calls, record
