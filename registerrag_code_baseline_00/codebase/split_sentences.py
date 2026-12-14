"""
Split MuSiQue paragraphs into coreference-resolved sentences with qwen2.5:7b (Ollama).

Hierarchy kept:
  question_id  ->  paragraph_id = "{question_id}__p{idx}"  ->  sentence_id = "{paragraph_id}__s{n}"

Usage:
  python split_sentences.py [input.json] [output.json]
Defaults: musique_30_sample.json -> musique_30_sentences.json
Resumable: already-processed paragraphs are cached in <output>.cache.jsonl.
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"

# qwen2.5:7b supports 32k context, but Ollama defaults to a small window and
# silently truncates the prompt beyond it. We set num_ctx explicitly and make
# sure prompt + output always fit inside it.
NUM_CTX = 8192
MAX_OUTPUT_TOKENS = 1536          # output is roughly the passage size + JSON overhead
CHARS_PER_TOKEN = 3.5             # conservative estimate for English text
MAX_RETRIES = 3

SYSTEM_PROMPT = """You are a text processing assistant. Your task is to split a passage into individual sentences and resolve coreferences so that each sentence is fully self-contained and unambiguous.

Rules:
1. Split the text at natural sentence boundaries only. Do not break compound or complex sentences into smaller parts — a sentence with multiple clauses is still ONE sentence.
2. For every pronoun or definite noun phrase that refers to a previously named entity (e.g., "It", "They", "The lake", "The company", "He", "She", "The organization", "The park", "The venue", "The site"), replace it with the most specific name introduced earlier in the same passage.
3. Apply rule 2 especially at the START of a sentence — if a sentence begins with "It", "They", "He", "She", "The [any noun]", or similar, ALWAYS substitute with the correct entity name.
4. Do not add, remove, or infer any information not present in the original text.
5. Do not rewrite or paraphrase — only substitute the referring expression; all other words must remain exactly as written.
6. If you are uncertain which entity a reference resolves to, leave the original text unchanged.
7. Output a JSON array of strings, one sentence per element, in the original order.

---
EXAMPLE:

Input passage:
\"\"\"
Lake Helena is a body of water along Prickly Pear Creek in Montana. It is 1,631 feet above sea level.
Wipac is a British automotive company based in Buckingham. The company moved to Buckingham in 1959 with 500 employees.
Contoocook Lake is a water body in New Hampshire. The lake forms the headwaters of the Contoocook River.
Splash Kingdom Waterpark is an Egyptian-beach themed water park located in Redlands, California. Splash Kingdom is the largest water park in the Inland Empire. The park also boasts a concert amphitheater, sports bar, and arcade.
\"\"\"

Output:
["Lake Helena is a body of water along Prickly Pear Creek in Montana.", "Lake Helena is 1,631 feet above sea level.", "Wipac is a British automotive company based in Buckingham.", "Wipac moved to Buckingham in 1959 with 500 employees.", "Contoocook Lake is a water body in New Hampshire.", "Contoocook Lake forms the headwaters of the Contoocook River.", "Splash Kingdom Waterpark is an Egyptian-beach themed water park located in Redlands, California.", "Splash Kingdom is the largest water park in the Inland Empire.", "Splash Kingdom Waterpark also boasts a concert amphitheater, sports bar, and arcade."]

---"""

USER_TEMPLATE = '''Passage:
"""
{passage}
"""

Return ONLY valid JSON array of strings. No explanation, no markdown, no extra text.'''


def est_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


# Max passage tokens so that system + user + passage + output <= NUM_CTX
PROMPT_OVERHEAD = est_tokens(SYSTEM_PROMPT) + est_tokens(USER_TEMPLATE) + 50
MAX_PASSAGE_TOKENS = min(
    NUM_CTX - PROMPT_OVERHEAD - MAX_OUTPUT_TOKENS,
    MAX_OUTPUT_TOKENS - 200,      # output must also fit in num_predict
)
MAX_PASSAGE_CHARS = int(MAX_PASSAGE_TOKENS * CHARS_PER_TOKEN)

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def rough_split(text: str) -> list[str]:
    """Regex sentence split; used for windowing and as last-resort fallback."""
    return [s.strip() for s in _SENT_BOUNDARY.split(text) if s.strip()]


def windows(text: str) -> list[str]:
    """Split an over-long passage into windows on sentence boundaries."""
    if len(text) <= MAX_PASSAGE_CHARS:
        return [text]
    out, cur = [], ""
    for s in rough_split(text):
        if cur and len(cur) + 1 + len(s) > MAX_PASSAGE_CHARS:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def call_llm(passage: str) -> str:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(passage=passage)},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT_TOKENS},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode("utf-8"))
    used = resp.get("prompt_eval_count", 0) + resp.get("eval_count", 0)
    if used >= NUM_CTX:
        print(f"  WARNING: context full ({used}/{NUM_CTX} tokens)")
    return resp["message"]["content"]


def parse_json_array(raw: str) -> list[str] | None:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(arr, list) and arr and all(isinstance(x, str) for x in arr):
        return [x.strip() for x in arr if x.strip()]
    return None


def split_passage(text: str) -> tuple[list[str], str]:
    """Returns (sentences, method). method = 'llm' or 'regex_fallback'."""
    sentences, method = [], "llm"
    for win in windows(text):
        result = None
        for _ in range(MAX_RETRIES):
            try:
                result = parse_json_array(call_llm(win))
            except Exception as e:  # network / server errors
                print(f"  LLM error: {e}")
                time.sleep(2)
            if result:
                break
        if not result:
            result, method = rough_split(win), "regex_fallback"
        sentences.extend(result)
    return sentences, method


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "musique_30_sample.json")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "musique_30_sentences.json")
    cache_path = dst.with_suffix(".cache.jsonl")

    data = json.loads(src.read_text(encoding="utf-8"))
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            cache[rec["paragraph_id"]] = rec

    total = sum(len(q["paragraphs"]) for q in data)
    print(f"{len(data)} questions, {total} paragraphs; num_ctx={NUM_CTX}, "
          f"max passage chars per call={MAX_PASSAGE_CHARS}")

    done = 0
    with cache_path.open("a", encoding="utf-8") as cf:
        for q in data:
            qid = q["id"]
            for p in q["paragraphs"]:
                pid = f"{qid}__p{p['idx']}"
                done += 1
                if pid in cache:
                    continue
                t0 = time.time()
                sents, method = split_passage(p["paragraph_text"])
                rec = {"paragraph_id": pid, "sentences": sents, "method": method}
                cache[pid] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                print(f"[{done}/{total}] {pid}: {len(sents)} sentences ({method}, {time.time()-t0:.1f}s)")

    # Build output: original fields preserved, plus ids and sentences
    out_questions, flat = [], []
    for q in data:
        qid = q["id"]
        q_out = dict(q)
        q_out["paragraphs"] = []
        for p in q["paragraphs"]:
            pid = f"{qid}__p{p['idx']}"
            rec = cache[pid]
            sent_objs = []
            for i, s in enumerate(rec["sentences"]):
                so = {
                    "sentence_id": f"{pid}__s{i}",
                    "paragraph_id": pid,
                    "question_id": qid,
                    "sentence_idx": i,
                    "text": s,
                }
                sent_objs.append(so)
                flat.append({**so, "paragraph_title": p["title"],
                             "is_supporting": p["is_supporting"],
                             "split_method": rec["method"]})
            q_out["paragraphs"].append({
                **p,
                "paragraph_id": pid,
                "question_id": qid,
                "split_method": rec["method"],
                "sentences": sent_objs,
            })
        out_questions.append(q_out)

    dst.write_text(json.dumps(out_questions, ensure_ascii=False, indent=2), encoding="utf-8")
    flat_path = dst.with_name(dst.stem + "_flat.jsonl")
    flat_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in flat) + "\n",
                         encoding="utf-8")
    fallbacks = sum(1 for r in cache.values() if r["method"] != "llm")
    print(f"Wrote {dst} and {flat_path}: {len(flat)} sentences, {fallbacks} regex fallbacks")


if __name__ == "__main__":
    main()