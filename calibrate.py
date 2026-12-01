"""Build calibration.json from known-human documents: span percentiles and highlight cuts."""
import argparse
import json
from pathlib import Path

from score import (BUCKETS, MIN_WORDS, SUFFIXES, find_spans, load_scorer, read_text, token_scores,
                   top_quantile_mean, word_scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="folder of known-human .txt, .md, .pdf or .docx files")
    ap.add_argument("-o", "--out", type=Path, default=Path(__file__).parent / "calibration.json")
    a = ap.parse_args()

    texts = [t for p in sorted(a.folder.iterdir()) if p.suffix.lower() in SUFFIXES
             for t in [read_text(p)] if len(t.split()) >= MIN_WORDS]
    if len(texts) < 2:
        ap.error(f"need at least 2 documents of {MIN_WORDS}+ words in {a.folder}")
    scorer = load_scorer()
    docs = [token_scores(scorer, t) for t in texts]
    window_docs, heldout = docs[0::2], docs[1::2]

    windows = {str(n): sorted(round(float(top_quantile_mean(c[k:k + n], scorer.rho)), 4)
                              for _, _, _, c, _, _ in window_docs for k in range(0, len(c) - n + 1, n))
               for n in BUCKETS}
    # each held-out human doc's most AI-like span; the cuts let at most 5% (any) / 1% (strong) of them through
    top = sorted((max((sp["human_percentile"]
                       for sp in find_spans(scorer, *d[:5], windows, word_scores(d[0], d[1], d[3]))), default=0.0)
                  for d in heldout), reverse=True)
    cal = {"source": a.folder.name, "n_window_docs": len(window_docs), "n_heldout_docs": len(heldout),
           "cut_any": top[int(0.05 * len(top))], "cut_strong": top[int(0.01 * len(top))],
           "windows": windows}
    a.out.write_text(json.dumps(cal), encoding="utf-8")
    print(f"{len(window_docs)} window docs, {len(heldout)} held-out docs, "
          f"windows per bucket {[len(v) for v in windows.values()]}")
    print(f"held-out docs with any span: {sum(x > 0 for x in top)}/{len(top)}, "
          f"cut_any {cal['cut_any']}, cut_strong {cal['cut_strong']} -> {a.out}")


if __name__ == "__main__":
    main()
