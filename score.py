"""Batch-score a folder of documents with MELD: results.csv, plus a JSON and an HTML report per document."""
import argparse
import csv
import html
import json
import os
import re
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path

import docx
import numpy as np
import pymupdf
import torch

PINNED = ("v83", 15187)
REVISION = "ddfc9c789b8c8d0f92d3774265316d418c96dc67"
LOCAL_MODEL = Path(__file__).parent / "models" / "meld"
# Without the local copy, as on a Kaio job, the pinned weights download outside the folder, so they don't come back
# with the outputs; it takes HF_TOKEN from an account with access to the model
MODEL_DIR = LOCAL_MODEL if (LOCAL_MODEL / "meld_config.json").exists() else Path.home() / ".cache" / "meld" / REVISION
if not (MODEL_DIR / "meld_config.json").exists():
    from huggingface_hub import snapshot_download
    snapshot_download("anon-review-meld-2026/meld", revision=REVISION, local_dir=MODEL_DIR)
sys.path.insert(0, str(MODEL_DIR))
from meld import Scorer, canonicalize, top_quantile_mean  # noqa: E402

STRATUM = "student_essay"
MIN_WORDS = 100  # MELD over-flags human text under ~100 words
SUFFIXES = {".txt", ".md", ".pdf", ".docx"}
BUCKETS = (32, 64, 128, 256, 512)
MIN_SPAN_SENTENCES, MIN_SPAN_TOKENS = 2, 40
FIELDS = ["file", "words", "n_tokens", "truncated", "score", "verdict", "family_hint", "task_hint",
          "highlights", "strong_highlights"]
PHRASE_WORDS, TOP_PHRASES, MIN_SENTENCE_TOKENS = 4, 3, 8
_BREAK = re.compile(r"[.!?][\"')\]]*(?=\s)|\n\s*\n")
_WORD = re.compile(r"\w+(?:['’]\w+)*")
_ABBREV = {"para", "paras", "ss", "ibid", "cf", "e.g", "i.e", "etc", "no", "nos", "art", "pp", "ch",
           "al", "mr", "mrs", "ms", "dr", "vol", "sec", "fig", "lj", "cj", "vs"}


def load_scorer(device: str | None = None) -> Scorer:
    cfg = json.loads((MODEL_DIR / "meld_config.json").read_text(encoding="utf-8"))
    if (cfg.get("version"), cfg.get("released_step")) != PINNED:
        raise SystemExit(f"Wrong MELD build in {MODEL_DIR}: version={cfg.get('version')} "
                         f"step={cfg.get('released_step')}, expected {PINNED}")
    return Scorer(str(MODEL_DIR), device=device)


def _docx_pages(document) -> list[str]:
    """Split on the page breaks Word saved at its last render; a paragraph goes to the page it starts on."""
    pages, cur = [], []
    for p in document.paragraphs:
        breaks = p.rendered_page_breaks
        if breaks and not getattr(breaks[0].preceding_paragraph_fragment, "text", "").strip():
            pages.append(cur)
            cur, breaks = [], breaks[1:]
        cur.append(p.text)
        for _ in breaks:
            pages.append(cur)
            cur = []
    pages.append(cur)
    return ["\n\n".join(pg) for pg in pages]


def read_pages(path: Path) -> tuple[list[str], bool]:
    """Text per page, and whether those are real pages (PDF, or DOCX that Word has paginated)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc], True
    if suffix == ".docx":
        pages = _docx_pages(docx.Document(path))
        return pages, len(pages) > 1
    return [path.read_text(encoding="utf-8")], False


def read_text(path: Path) -> str:
    return "\n\n".join(read_pages(path)[0])


def canonical_pages(pages: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Canonical text built page by page, with (start_char, page_number) for each non-empty page."""
    parts, index, pos = [], [], 0
    for number, page in enumerate(pages, 1):
        if t := canonicalize(page):
            index.append((pos, number))
            parts.append(t)
            pos += len(t) + 2
    return "\n\n".join(parts), index


def pages_of(index: list[tuple[int, int]], start: int, end: int) -> list[int]:
    starts = [s for s, _ in index]
    first, last = index[bisect_right(starts, start) - 1][1], index[bisect_right(starts, end - 1) - 1][1]
    return list(range(first, last + 1))


def verdict(score: float, cuts: dict) -> str:
    if score > cuts["fpr_0.01"]:
        return "strong AI signal"
    if score > cuts["fpr_0.05"]:
        return "possible AI signal"
    return "no signal"


@torch.no_grad()
def token_scores(scorer: Scorer, text: str):
    """Canonical text, token char offsets, and per-token s/c/o scores, windowed exactly as Scorer.score."""
    text = canonicalize(text)
    enc = scorer.tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    if not enc["input_ids"]:
        raise ValueError("no scoreable tokens in input")
    truncated = len(enc["input_ids"]) > scorer.cap
    ids, offsets = enc["input_ids"][:scorer.cap], enc["offset_mapping"][:scorer.cap]
    parts = []
    for i in range(0, len(ids), scorer.window):
        inp = torch.tensor([[scorer.cls_id, *ids[i:i + scorer.window], scorer.sep_id]], device=scorer.device)
        s, c, o = scorer.model.token_scores(inp, torch.ones_like(inp))
        parts.append((s[0, 1:-1].cpu(), c[0, 1:-1].cpu(), o[0, 1:-1].cpu()))
    s, c, o = (torch.cat(p) for p in zip(*parts))
    return text, offsets, s, c, o, truncated


def viterbi_spans(c, G=7, tau_agg=1.0, switch_cost=4.0):
    """Two-state (human/AI) decode of per-token scores into AI runs, from the MELD paper's appendix (arXiv 2605.06903)."""
    e = np.asarray(c, dtype=np.float64) - tau_agg * np.log(G)
    em = np.stack([-e, e], axis=1)
    n = len(e)
    score = np.zeros((n, 2)); back = np.zeros((n, 2), dtype=int)
    score[0] = em[0]
    for t in range(1, n):
        for s in (0, 1):
            stay, move = score[t-1, s], score[t-1, 1-s] - switch_cost
            back[t, s] = s if stay >= move else 1 - s
            score[t, s] = max(stay, move) + em[t, s]
    path = np.zeros(n, dtype=int); path[-1] = int(score[-1].argmax())
    for t in range(n - 1, 0, -1):
        path[t-1] = back[t, path[t]]
    spans, start = [], None
    for t, s in enumerate(path):
        if s == 1 and start is None: start = t
        if s == 0 and start is not None: spans.append((start, t)); start = None
    if start is not None: spans.append((start, n))
    return spans


def sentence_cuts(text: str) -> list[int]:
    """Sentence start offsets plus len(text); sentence k is text[cuts[k]:cuts[k+1]]."""
    cuts = [0]
    for m in _BREAK.finditer(text):
        if m.group()[0] == ".":
            word = text[cuts[-1]:m.start()].rsplit(None, 1)[-1:]
            w = word[0].lstrip("([").lower() if word else ""
            if len(w) == 1 or w in _ABBREV:  # s. v. J. para. ibid. e.g.
                continue
        if text[cuts[-1]:m.end()].strip():
            cuts.append(m.end())
    if cuts[-1] < len(text):
        cuts.append(len(text))
    return cuts


def word_scores(text: str, offsets, c) -> list[tuple[int, int, float]]:
    """(start, end, score) for each word, scored by its most AI-like token."""
    starts, ends = [a for a, _ in offsets], [b for _, b in offsets]
    out = []
    for m in _WORD.finditer(text):
        lo, hi = bisect_right(ends, m.start()), bisect_left(starts, m.end())
        if lo < hi:
            out.append((m.start(), m.end(), float(c[lo:hi].max())))
    return out


def explain(text: str, tok_starts, c, words, sentences) -> dict:
    """A span's most AI-like phrases (runs of words by mean score) and sentence (by mean token score)."""
    runs, best = [], None
    for a, b in sentences:  # phrases stay inside one sentence
        ws = words[bisect_left(words, (a,)):bisect_left(words, (b,))]
        runs += [(sum(w[2] for w in ws[k:k + PHRASE_WORDS]) / PHRASE_WORDS, ws[k][0], ws[k + PHRASE_WORDS - 1][1])
                 for k in range(len(ws) - PHRASE_WORDS + 1)]
        u0, u1 = bisect_left(tok_starts, a), bisect_left(tok_starts, b)
        if u1 - u0 >= MIN_SENTENCE_TOKENS and (best is None or c[u0:u1].mean() > best[0]):
            best = (float(c[u0:u1].mean()), a, b)
    phrases = []
    for score, a, b in sorted(runs, reverse=True):
        if all(b <= p["start_char"] or a >= p["end_char"] for p in phrases):
            phrases.append({"text": text[a:b], "start_char": a, "end_char": b, "score": round(score, 2)})
            if len(phrases) == TOP_PHRASES:
                break
    return {"top_phrases": phrases,
            "top_sentence": best and {"text": text[best[1]:best[2]], "start_char": best[1], "end_char": best[2],
                                      "score": round(best[0], 2)}}


def stripped(text: str, a: int, b: int) -> tuple[int, int]:
    """text[a:b]'s bounds without its surrounding whitespace."""
    chunk = text[a:b]
    return a + len(chunk) - len(chunk.lstrip()), a + len(chunk.rstrip())


def human_percentile(windows: dict, n_tokens: int, score: float) -> float:
    """Share of human windows of the nearest smaller length that score below this span."""
    ref = windows[str(max(b for b in BUCKETS if b <= max(n_tokens, BUCKETS[0])))]
    return round(100.0 * bisect_left(ref, score) / len(ref), 2)


def hints(scorer: Scorer, s, o) -> dict:
    return {"family_hint": scorer.cfg["families"][int(top_quantile_mean(s, scorer.rho).argmax())],
            "task_hint": scorer.cfg["ops"][int(top_quantile_mean(o, scorer.rho).argmax())]}


def find_spans(scorer: Scorer, text, offsets, s, c, o, windows: dict, words) -> list[dict]:
    """Viterbi AI runs snapped out to whole sentences, merged across 1-sentence gaps, short ones dropped."""
    cuts = sentence_cuts(text)
    ranges = []
    for t0, t1 in viterbi_spans(c.numpy()):
        i = bisect_right(cuts, offsets[t0][0]) - 1
        j = bisect_right(cuts, offsets[t1 - 1][1] - 1)
        if ranges and i - ranges[-1][1] <= 1:
            ranges[-1][1] = max(ranges[-1][1], j)
        else:
            ranges.append([i, j])
    tok_starts = [a for a, _ in offsets]
    spans = []
    for i, j in ranges:
        t0, t1 = bisect_left(tok_starts, cuts[i]), bisect_left(tok_starts, cuts[j])
        if j - i < MIN_SPAN_SENTENCES or t1 - t0 < MIN_SPAN_TOKENS:
            continue
        a, b = stripped(text, cuts[i], cuts[j])
        score = float(top_quantile_mean(c[t0:t1], scorer.rho))
        spans.append({"start_char": a, "end_char": b, "n_tokens": t1 - t0,
                      "score": round(score, 3), "mean": round(float(c[t0:t1].mean()), 3),
                      "human_percentile": human_percentile(windows, t1 - t0, score),
                      # a token leans AI when some family's centre is nearer than every human anchor
                      "leans_ai_pct": round(100 * float((s[t0:t1].amax(-1) > 0).float().mean()), 1),
                      **hints(scorer, s[t0:t1], o[t0:t1]),
                      **explain(text, tok_starts, c, words, [stripped(text, cuts[k], cuts[k + 1]) for k in range(i, j)]),
                      "text": text[a:b]})
    return spans


def analyse(scorer: Scorer, path: Path, cal: dict) -> dict:
    """Per-document report: score and verdict, spans levelled by the calibration's cuts, and the scored text."""
    pages, paginated = read_pages(path)
    report = {"file": path.name, "model": {"revision": REVISION, "version": PINNED[0]},
              "words": sum(len(p.split()) for p in pages)}
    if report["words"] < MIN_WORDS:
        return {**report, "skipped": f"under {MIN_WORDS} words"}
    text, index = canonical_pages(pages)
    canon, offsets, s, c, o, truncated = token_scores(scorer, text)
    if not paginated or canon != text:  # page starts are offsets into text, so they only hold if canon matches
        index = None
    score = float(top_quantile_mean(c, scorer.rho))
    spans = find_spans(scorer, canon, offsets, s, c, o, cal["windows"], word_scores(canon, offsets, c))
    for sp in spans:
        p = sp["human_percentile"]
        sp["level"] = "strong" if p > cal["cut_strong"] else "possible" if p > cal["cut_any"] else "none"
        sp["pages"] = pages_of(index, sp["start_char"], sp["end_char"]) if index else None
    return {**report, "n_tokens": len(c), "truncated": truncated,
            "document": {"score": round(score, 3),
                         "verdict": verdict(score, scorer.cfg["score_offsets"]["strata"][STRATUM]),
                         "threshold_source": f"meld {STRATUM}", **hints(scorer, s, o)},
            "calibration": {k: cal[k] for k in ("source", "n_window_docs", "n_heldout_docs", "cut_any", "cut_strong")},
            "spans": spans, "page_starts": index, "text": canon}


def csv_row(r: dict) -> dict:
    levels = [sp["level"] for sp in r.get("spans", [])]
    doc = r.get("document", {})
    status = doc.get("verdict") or (f"skipped: {r['skipped']}" if "skipped" in r else f"error: {r.get('error')}")
    return {"file": r["file"], "words": r.get("words"), "n_tokens": r.get("n_tokens"), "truncated": r.get("truncated"),
            "score": doc.get("score"), "verdict": status,
            "family_hint": doc.get("family_hint"), "task_hint": doc.get("task_hint"),
            "highlights": sum(lv != "none" for lv in levels), "strong_highlights": levels.count("strong")}


_CSS = """body{font:16px/1.6 Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#222;background:#fff}
.banner{background:#f3f4f6;border-left:4px solid #6b7280;padding:.6rem .9rem;font:14px system-ui,sans-serif}
table{font:14px system-ui,sans-serif;border-collapse:collapse;margin:1rem 0}td{padding:.15rem 1rem .15rem 0;vertical-align:top}
.text{white-space:pre-wrap}mark{border-radius:2px;cursor:help}mark.strong{background:#fca5a5}mark.possible{background:#fde68a}
.page{display:block;margin:1.2rem 0 .3rem;border-top:1px solid #d1d5db;font:12px system-ui,sans-serif;color:#6b7280}"""


def render_html(r: dict) -> str:
    """Reviewer page: the scored text with spans shaded by level, details on hover, and page markers."""
    tags = []
    for sp in r["spans"]:
        if sp["level"] == "none":
            continue
        where = sp["pages"] and (f"page {sp['pages'][0]}" if len(sp["pages"]) == 1
                                 else f"pages {sp['pages'][0]}-{sp['pages'][-1]}")
        tip = (f"{sp['level']}: reads more AI-like than {sp['human_percentile']}% of human passages of this length\n"
               f"{sp['leans_ai_pct']}% of it leans AI; bold: its most AI-like phrases, underlined: its most AI-like sentence\n"
               f"score {sp['score']}, hints {sp['family_hint']}, {sp['task_hint']}" + (f", {where}" if where else ""))
        tags += [(sp["start_char"], 2, f'<mark class="{sp["level"]}" title="{html.escape(tip)}">'),
                 (sp["end_char"], 0, "</mark>")]
        if top := sp["top_sentence"]:
            tags += [(top["start_char"], 3, "<u>"), (top["end_char"], -1, "</u>")]
        for p in sp["top_phrases"]:
            tags += [(p["start_char"], 4, "<b>"), (p["end_char"], -2, "</b>")]
    tags += [(start, 1, f'<span class="page">page {n}</span>') for start, n in r["page_starts"] or []]
    body, pos = [], 0
    for at, _, tag in sorted(tags):
        body += [html.escape(r["text"][pos:at]), tag]
        pos = at
    body.append(html.escape(r["text"][pos:]))
    d, levels = r["document"], [sp["level"] for sp in r["spans"]]
    return f"""<!doctype html><meta charset="utf-8"><title>{html.escape(r['file'])}</title><style>{_CSS}</style>
<h1>{html.escape(r['file'])}</h1>
<p class="banner">Scores describe how the text reads, not who wrote it. Use them to start a conversation, never as proof.</p>
<table>
<tr><td>Document</td><td>score {d['score']}: {d['verdict']} (thresholds: {d['threshold_source']})</td></tr>
<tr><td>Highlights</td><td>{levels.count('strong')} <mark class="strong">strong</mark>, {levels.count('possible')} \
<mark class="possible">possible</mark>; hover one for its details</td></tr>
<tr><td>In each</td><td><b>bold</b>: its most AI-like phrases; <u>underlined</u>: its most AI-like sentence</td></tr>
<tr><td>Hints</td><td>{d['family_hint']}, {d['task_hint']}</td></tr>
<tr><td>Model</td><td>MELD {r['model']['version']} @ {r['model']['revision']}, calibration: {html.escape(r['calibration']['source'])}</td></tr>
</table>
<div class="text">{"".join(body)}</div>
"""


def write_patterns(path: Path, highlighted: list[tuple[str, dict]]):
    """Every highlighted passage's most AI-like phrases and sentence, most AI-like first, to review across a batch."""
    rows = [("phrase", p["score"], file, p["text"]) for file, sp in highlighted for p in sp["top_phrases"]]
    rows += [("sentence", sp["top_sentence"]["score"], file, sp["top_sentence"]["text"])
             for file, sp in highlighted if sp["top_sentence"]]
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["kind", "score", "file", "text"])
        out.writerows(sorted(rows, key=lambda r: (r[0], -r[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=os.environ.get("INPUT"),
                    help="folder of .txt, .md, .pdf or .docx files (default: INPUT, as a Kaio job sets it)")
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("out"))
    ap.add_argument("--calibration", type=Path, default=Path(__file__).parent / "calibration.json",
                    help="from calibrate.py on known-human documents")
    ap.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    a = ap.parse_args()
    if a.folder is None:
        ap.error("give a folder of documents, or set INPUT")

    files = sorted(p for p in a.folder.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        ap.error(f"no {', '.join(sorted(SUFFIXES))} files in {a.folder}")
    if not a.calibration.exists():
        ap.error(f"{a.calibration} not found; run calibrate.py on a folder of known-human documents first")
    cal = json.loads(a.calibration.read_text(encoding="utf-8"))
    scorer = load_scorer(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"MELD {PINNED[0]} on {scorer.device}, {len(files)} files, calibration: {cal['source']}")

    highlighted = []
    with (a.out_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for path in files:
            try:
                r = analyse(scorer, path, cal)
            except Exception as e:  # one bad file shouldn't stop the batch
                r = {"file": path.name, "error": str(e)}
            (a.out_dir / f"{path.name}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
            if "document" in r:
                (a.out_dir / f"{path.name}.html").write_text(render_html(r), encoding="utf-8")
                highlighted += [(path.name, sp) for sp in r["spans"] if sp["level"] != "none"]
            row = csv_row(r)
            w.writerow(row)
            f.flush()
            print(f"{row['file']:<32} {row['score'] if row['score'] is not None else '':>7}  {row['verdict']:<20} "
                  f"highlights {row['highlights']} ({row['strong_highlights']} strong)")
    write_patterns(a.out_dir / "patterns.csv", highlighted)
    print(f"Wrote {a.out_dir}")


if __name__ == "__main__":
    main()
