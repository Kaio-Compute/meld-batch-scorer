"""Run MELD over DACTYL's test split: how its verdicts line up with the labels, and the phrases, sentences and
paragraphs it reads as most AI."""
import argparse
import csv
import json
import os
import random
import re
import statistics
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from score import (_WORD, MIN_SENTENCE_TOKENS, MIN_WORDS, STRATUM, canonicalize, explain, load_scorer, sentence_cuts,
                   stripped, token_scores, top_quantile_mean, word_scores)

DATA_REPO, DATA_REVISION = "ShantanuT01/DACTYL", "d4175fd68ac7c5890afe24fb387a4ad76053a4be"
DOMAINS = ("student_essays", "abstracts", "news", "RedditWritingPrompts")  # tweets and reviews run under MIN_WORDS
NGRAMS = (1, 2, 3)
MIN_DOCS = 10  # phrases and openers seen in fewer texts are left out of the tables
_FLAT = str.maketrans({"–": "-", "…": "..."})
# DACTYL's human Reddit stories, and some of its human news and essays, come tokenized ("was n't", "It ’ s",
# ``quotes'') or with apostrophes turned into spaces ("don t", "Trump s")
_DETOK = [(re.compile(r"\s+(n['’]t)\b"), r"\1"),
          (re.compile(r"(\w)\s+(['’])\s*(s|d|ll|re|ve|m)\b", re.I), r"\1\2\3"),
          (re.compile(r"\b(\w+n) t\b"), r"\1't"),
          (re.compile(r"\b(\w+) s\b"), r"\1's"),
          (re.compile(r"\b(I) m\b"), r"\1'm"),
          (re.compile(r"\b(I|you|we|they|he|she|it|that|there|who) (re|ve|ll|d)\b", re.I), r"\1'\2"),
          (re.compile(r"``\s*|\s*''"), '"'),
          (re.compile(r"\s+([,.;:!?%)\]])"), r"\1"),
          (re.compile(r"([(\[])\s+"), r"\1")]


def plain(text: str) -> str:
    """Detokenized paragraphs, with the typography MELD's normaliser leaves alone folded."""
    paras = []
    for p in re.split(r"\n\s*\n", text):
        t = " ".join(p.translate(_FLAT).split())
        for pattern, repl in _DETOK:
            t = pattern.sub(repl, t)
        if t:
            paras.append(t)
    return "\n\n".join(paras)


def load_docs(path: Path, per_class: int, seed: int) -> list[dict]:
    """Per domain, up to per_class human texts and per_class AI texts split evenly over the 11 LLMs."""
    rows = pq.read_table(path, columns=["id", "text", "domain", "model"]).to_pylist()
    pools = defaultdict(list)
    for r in rows:
        # the Llama-3.2-1B rows are DACTYL's adversarial set, not one of its 11 LLMs
        if r["domain"] in DOMAINS and "Llama-3.2-1B" not in r["model"] and len((r["text"] or "").split()) >= MIN_WORDS:
            pools[(r["domain"], r["model"])].append(r)
    rng = random.Random(seed)
    docs = []
    for d in DOMAINS:
        llms = sorted(m for dm, m in pools if dm == d and m != "human")
        for m, k in [("human", per_class), *((m, per_class // len(llms)) for m in llms)]:
            pool = sorted(pools[(d, m)], key=lambda r: r["id"])
            docs += rng.sample(pool, min(k, len(pool)))
    return docs


def units(canon: str, cuts: list[int]) -> list[tuple[int, int]]:
    """Non-empty stripped (start, end) spans between consecutive cut offsets."""
    return [ab for k in range(len(cuts) - 1) if (ab := stripped(canon, cuts[k], cuts[k + 1]))[1] > ab[0]]


def tally(table, label: str, kind: str, spans, canon, tok_starts, c, words):
    """Mean token score by position (first, middle, last of 3 or more) and by opening two words."""
    rows = []
    for a, b in spans:
        u0, u1 = bisect_left(tok_starts, a), bisect_left(tok_starts, b)
        ws = words[bisect_left(words, (a,)):bisect_left(words, (b,))]
        if u1 - u0 >= MIN_SENTENCE_TOKENS and len(ws) >= 2:
            rows.append((float(c[u0:u1].mean()), " ".join(canon[w[0]:w[1]].lower() for w in ws[:2])))
    for j, (m, opener) in enumerate(rows):
        keys = [(label, f"{kind}_opener", opener)]
        if len(rows) >= 3:
            keys.append((label, f"{kind}_position", "first" if j == 0 else "last" if j == len(rows) - 1 else "middle"))
        for key in keys:
            table[key][0] += 1
            table[key][1] += m


def verdict(score: float, cuts: dict) -> str:
    return "strong" if score > cuts["fpr_0.01"] else "possible" if score > cuts["fpr_0.05"] else "none"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/dactyl/test.parquet"),
                    help="DACTYL's test.parquet; downloads the pinned revision when missing")
    ap.add_argument("--per-class", type=int, default=int(os.environ.get("PER_CLASS", 1200)),
                    help="human texts, and AI texts, per domain (a Kaio job sets PER_CLASS)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("study"))
    a = ap.parse_args()
    if not a.data.exists():
        from huggingface_hub import hf_hub_download
        a.data = Path(hf_hub_download(DATA_REPO, "test.parquet", repo_type="dataset", revision=DATA_REVISION))

    docs_in = load_docs(a.data, a.per_class, a.seed)
    scorer = load_scorer()
    cuts = scorer.cfg["score_offsets"]["strata"][STRATUM]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(docs_in)} texts from {', '.join(DOMAINS)}")

    grams = defaultdict(lambda: [0, 0, 0.0])  # (label, n, phrase) -> texts, occurrences, total score
    structure = defaultdict(lambda: [0, 0.0])  # (label, kind, key) -> units, total score
    docs = []
    for i, r in enumerate(tqdm(docs_in, desc="texts", mininterval=30)):
        if i % 1000 == 999:  # save as we go
            write(a.out_dir / "docs.csv", docs)
        canon, offsets, s, c, _, _ = token_scores(scorer, plain(r["text"]))
        tok_starts, words = [x for x, _ in offsets], word_scores(canon, offsets, c)
        sentences = units(canon, sentence_cuts(canon))
        paragraphs = units(canon, [0, *(m.end() for m in re.finditer(r"\n\n", canon)), len(canon)])
        label = "human" if r["model"] == "human" else "ai"
        score = float(top_quantile_mean(c, scorer.rho))
        ex = explain(canon, tok_starts, c, words, sentences)
        lengths = [len(words[bisect_left(words, (x,)):bisect_left(words, (y,))]) for x, y in sentences]
        docs.append({"id": r["id"], "domain": r["domain"], "model": r["model"], "label": label, "words": len(words),
                     "paragraphs": len(paragraphs), "sentences": len(lengths),
                     "sentence_words_mean": round(statistics.mean(lengths), 1),
                     "sentence_words_sd": round(statistics.pstdev(lengths), 1),
                     "score": round(score, 3), "verdict": verdict(score, cuts),
                     "leans_ai_pct": round(100 * float((s.amax(-1) > 0).float().mean()), 1),
                     "top_phrases": " | ".join(p["text"] for p in ex["top_phrases"]),
                     "top_sentence": ex["top_sentence"]["text"] if ex["top_sentence"] else ""})
        seen = set()
        for x, y in sentences:
            ws = words[bisect_left(words, (x,)):bisect_left(words, (y,))]
            for n in NGRAMS:
                for k in range(len(ws) - n + 1):
                    key = (label, n, " ".join(canon[w[0]:w[1]].lower() for w in ws[k:k + n]))
                    g = grams[key]
                    g[1] += 1
                    g[2] += sum(w[2] for w in ws[k:k + n]) / n
                    if key not in seen:
                        seen.add(key)
                        g[0] += 1
        tally(structure, label, "sentence", sentences, canon, tok_starts, c, words)
        tally(structure, label, "paragraph", paragraphs, canon, tok_starts, c, words)

    write(a.out_dir / "docs.csv", docs)
    n_docs = {lb: sum(d["label"] == lb for d in docs) for lb in ("ai", "human")}
    rows = []
    for (label, n, phrase), (nd, occ, total) in grams.items():
        if label == "ai":
            h = grams.get(("human", n, phrase), [0, 0, 0.0])
            if nd + h[0] >= MIN_DOCS:
                rows.append({"n": n, "text": phrase, "ai_docs_pct": round(100 * nd / n_docs["ai"], 2),
                             "human_docs_pct": round(100 * h[0] / n_docs["human"], 2),
                             "ai_mean_score": round(total / occ, 2),
                             "human_mean_score": round(h[2] / h[1], 2) if h[1] else None})
    write(a.out_dir / "phrasings.csv", sorted(rows, key=lambda r: (r["n"], -r["ai_mean_score"])))
    write(a.out_dir / "structure.csv", sorted(
        ({"label": lb, "kind": kind, "key": key, "units": n, "mean_score": round(t / n, 2)}
         for (lb, kind, key), (n, t) in structure.items() if kind.endswith("position") or n >= MIN_DOCS),
        key=lambda r: (r["kind"], r["label"], -r["mean_score"])))

    summary = {"data": f"{DATA_REPO}@{DATA_REVISION} test", "texts": n_docs, "thresholds": STRATUM,
               "by_domain": {}, "by_model": {}}
    for d in DOMAINS:
        ai, hu = ([x for x in docs if x["domain"] == d and x["label"] == lb] for lb in ("ai", "human"))
        summary["by_domain"][d] = {"ai_flagged_pct": pct(ai, lambda x: x["verdict"] != "none"),
                                   "ai_strong_pct": pct(ai, lambda x: x["verdict"] == "strong"),
                                   "human_flagged_pct": pct(hu, lambda x: x["verdict"] != "none"),
                                   "human_strong_pct": pct(hu, lambda x: x["verdict"] == "strong")}
    for m in sorted({x["model"] for x in docs}):
        ds = [x for x in docs if x["model"] == m]
        summary["by_model"][m] = {"n": len(ds), "flagged_pct": pct(ds, lambda x: x["verdict"] != "none"),
                                  "strong_pct": pct(ds, lambda x: x["verdict"] == "strong")}
    for lb in ("ai", "human"):
        ds = [x for x in docs if x["label"] == lb]
        summary[lb] = {k: round(float(np.median([x[k] for x in ds])), 1)
                       for k in ("leans_ai_pct", "sentence_words_mean", "sentence_words_sd", "paragraphs")}
    summary["phrases"] = phrase_coverage(rows, docs, {r["id"]: lowered(r["text"]) for r in docs_in})
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def phrase_coverage(rows: list[dict], docs: list[dict], texts: dict) -> dict:
    """How many AI texts use none of the phrases AI texts favour (in 2%+ of them, 10x+ as often), and human texts any."""
    top = [r["text"] for r in rows if float(r["ai_docs_pct"]) >= 2
           and (float(r["ai_docs_pct"]) + .05) / (float(r["human_docs_pct"]) + .05) >= 10]
    pats = [re.compile(r"\b" + re.escape(t) + r"\b") for t in top]
    used = {i: any(p.search(t) for p in pats) for i, t in texts.items()}
    out = {"phrases": len(top)}
    for lb in ("ai", "human"):
        ds = [d for d in docs if d["label"] == lb]
        out[f"{lb}_using_none_pct"] = pct(ds, lambda d: not used[d["id"]])
        out[f"{lb}_using_none_flagged_pct"] = pct([d for d in ds if not used[d["id"]]], lambda d: d["verdict"] != "none")
    return out


def lowered(text: str) -> str:
    """The text's words, lowercased, as the phrase tables count them."""
    return " ".join(m.group().lower() for m in _WORD.finditer(canonicalize(plain(text))))


def pct(items, cond) -> float | None:
    return round(100 * sum(map(cond, items)) / len(items), 1) if items else None


def write(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
