# MELD batch scorer

Which passages of a submitted paper read as AI-written, and how sure can a reviewer be before raising it?

![The report for a 3-page PDF of five abstracts, two of them AI-written: the two AI abstracts are highlighted, from the top of page 2 to the middle of page 3, and the human text around them isn't; inside the highlight, its most AI-like phrases are bold and its most AI-like sentence is underlined](demo/report.png)

*The report for `samples/mixed_02.pdf`: five abstracts from MELD-eval on 3 pages, two human, then two AI, then one human. It highlights the two AI abstracts, from the top of page 2 to the middle of page 3, and none of the human text. Inside the highlight, its most AI-like phrases are bold and its most AI-like sentence is underlined. Cut to the header and the passage's two edges; every sample's full report is in [`demo/reports/`](demo/reports/).*

AI-writing detection is easy to get wrong in the way that hurts. A detector that flags one honest paper in twenty does more harm than one that misses some AI text, so what counts is how much AI text it catches at a very low false-positive rate. It has to hold up when text is paraphrased, run through a humanizer, or salted with look-alike and invisible characters. It has to keep up as new models appear every few months. And a single score per document helps a reviewer little: they need to see which passages drove it.

[MELD](https://arxiv.org/abs/2605.06903), by Chenjun Li, Cheng Wan, Haomiao Chen and Johannes C. Paetzold (Cornell University, 2026), ranks first among open-source detectors on the public [RAID leaderboard](https://raid-bench.xyz). It catches 99.24% of AI text at a 1% false-positive rate under RAID's attacks, and 99.7% on MELD-eval, which is built from four chat models outside its training data. Normalising the input absorbs look-alike and invisible-character attacks completely. A new model family can be added from about 64 examples without retraining. Thresholds come from human text alone, so it can be recalibrated for a new group of writers without any AI examples. It scores every token, so it can point at passages, and at 1B parameters it fits a laptop GPU. It reads English only, as its model card says, so this repo is for English documents.

Official: [paper](https://arxiv.org/abs/2605.06903) · [code](https://anonymous.4open.science/r/MELD-4D74/README.md) · [model](https://huggingface.co/anon-review-meld-2026/meld) · [MELD-eval](https://huggingface.co/datasets/anon-review-meld-2026/meld-eval) · [demo](https://anon-review-meld-2026-meld.static.hf.space/index.html)

MELD's own code is a research tool. It scores plain text or JSONL, fits document thresholds, and evaluates. Its spans are raw runs of tokens labelled AI or human, with no confidence attached. For a score on plain text, that is all you need. A reviewer has a different starting point: a folder of PDFs and Word files, and a question about specific passages. This repo fills that gap:
- It reads submissions as they arrive and keeps track of pages.
- It turns token runs into whole-sentence passages and gives each a confidence: how it ranks against human passages of the same length.
- It explains each passage: how much of it leans AI, and the phrases and sentence that read most AI-like.
- It sets highlight cuts so that only a small, measured share of human documents gets flagged.
- It writes a CSV for the batch and an HTML page per document for the reviewer, who makes the call. A score describes how text reads, not who wrote it.

The model's judgement is untouched: the repo runs MELD's released weights and `meld.py` unchanged, pinned and checked, and its per-token path reproduces MELD's own document score. Run locally, documents never leave the machine; without a GPU, a batch can run as a [Kaio](https://kaion5.com) job instead.

**So far:** the pipeline works end to end. Span confidence is calibrated on a stand-in, 80 human MELD-eval documents in `reference/`, until known-human papers like the ones being scored are available. None of its 40 held-out documents gets a highlight, so both highlight cuts sit at zero and every highlight shows as strong until it's recalibrated.

## How MELD works

- **Model:** a supervised encoder. [Ettin-1B](https://arxiv.org/abs/2507.11412) (ModernBERT family, 8,192-token context) feeds a small head that maps every token into a 48-dimensional style space.
- **Scoring:** human writing has 8 learned anchors in that space. The released model (v83) has a centre for each of 60 generators: 53 named ones, from GPT-2 to GPT-5 and Claude Sonnet 4.6, and one for the rest of each of 7 families. A token's family score is how much nearer it sits to that family's nearest centre than to the closest human anchor. The family scores combine into one AI score per token. The document score is the mean of the top 25% of token scores, so a few AI paragraphs aren't diluted by human text. Six task centres (generate, polish, paraphrase, humanize, summarize, expand) give a rewrite-task hint the same way.
- **Training:** one class-balanced AI-vs-human test per family, all sharing the human anchors. The data is 10.3M examples from 78 generators. It includes over a million AI rewrites of pre-2021 arXiv passages paired with their originals, so the model learns how text was written rather than what it is about.

## MELD on 9,600 texts

Lecturers check assessments for AI where it isn't allowed, and a wrong flag can mean an honest student is penalised. So we tested MELD on a public dataset, to see how often it gets each kind of text right and which human writing it mistakes for AI.

We ran the scorer over about 9,600 texts from [DACTYL](https://huggingface.co/datasets/ShantanuT01/DACTYL): student essays, abstracts, news and Reddit stories. Half were written by people. The other half came from 11 LLMs, including GPT-4o, Claude 3.5, Gemini 1.5, Llama 3, Mistral and DeepSeek-V3, each asked to write like a human. It ran as one Kaio job on a T4: about 50 minutes, $0.61.

**How it matches the labels.** MELD flagged 99% of the AI texts and 7% of the human ones. The human texts it flagged were mostly formal essays and abstracts, and few of them strongly. The Llama models were the hardest to catch.

**Reading the score.** A document's score is how much nearer its most AI-like quarter sits to an AI model's style than to human writing. Below zero leans human, above zero leans AI, and in practice it runs from about −8 to +6. Above 1.38 is a strong AI signal, a score 1% of MELD's human student essays reach; above −1.87 is a possible one, reached by 5%. Here the human texts had a median of −5.9 and the AI texts +4.9. 99% of the texts with a strong signal were AI, while 4 in 5 with only a possible one were human, so a possible signal on its own says little.

**What it picks up.** Almost all of an AI text reads as AI, and almost none of a human text does, but no phrase gives a text away on its own. We took the 100 phrases the AI texts use far more often than the human ones, such as "plays a crucial role in" and "insights into". 1 in 5 AI texts uses none of them, and MELD still flags almost all of those, while 1 in 8 human texts uses at least one. MELD scores every word in context, so a report can show which passages, phrases and sentence drive a score. It can't be turned into a rule a person could check.

**What gets human writing flagged.** Formal, polished prose with long, balanced sentences, as in academic essays. The scorer's cut-offs come from MELD's own student essays, so a reviewer can recalibrate them on their writers' work with `calibrate.py`.

These results hold for DACTYL's texts and 2024 models; other writing and newer models may differ.

*DACTYL's human texts lost their paragraph breaks and some apostrophes, so `study.py` repairs them before comparing. The full tables are in `study/`.*

## Pipeline

1. Read each PDF, DOCX, TXT or MD file page by page; skip files under 100 words.
2. Normalise with `meld.py`, then score 2,048-token windows to get a score per token.
3. Compare the document score with MELD's student-essay thresholds. Above the 1% false-positive cut (1.38) is `strong AI signal`, above the 5% cut (−1.87) is `possible AI signal`.
4. Decode AI runs with the paper's two-state Viterbi decoder (switch cost 4). Widen them to whole sentences, merge runs one sentence apart, and drop any under 2 sentences or 40 tokens.
5. A span's confidence is the share of human passages of similar length in `calibration.json` that score lower. Its level comes from cuts that leave at most 5% of held-out human documents with any highlight, and 1% with a strong one.
6. Explain each span from the same token scores: the share of its tokens that lean AI (some family's centre nearer than every human anchor), its 3 most AI-like 4-word phrases within a sentence, by mean word score, and its most AI-like sentence of 8 or more tokens, by mean token score.
7. Write `out/results.csv`, plus a JSON and an HTML page per document. The HTML shades spans by level, bolds each span's phrases, underlines its sentence and shows details on hover. `out/patterns.csv` lists every highlight's phrases and sentence across the batch, most AI-like first, to review recurring patterns. Pages are exact for PDF, approximate for DOCX (from Word's last layout), and absent for text files.

## Setup and run

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate          # .venv/bin/activate on Linux/macOS
python -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
pip install -r requirements.txt        # CUDA 12.6 build of torch
hf auth login                          # after requesting access on the model page
hf download anon-review-meld-2026/meld \
  --revision ddfc9c789b8c8d0f92d3774265316d418c96dc67 --local-dir models/meld

python score.py samples                 # or any folder; --device cpu works, slower
python calibrate.py reference           # rebuilds calibration.json from known-human documents
```

The third line gives the venv pip 26.2.2, checked by hash, before it installs anything: the pip a new venv starts with
still trusts the compromised emSign root.

The weights are fp32, about 4.1 GB, and a 6 GB GPU is enough. The scripts refuse to run unless the config reports version `v83` and step `15187`. Its normalisation also folds em dashes to commas. `samples/` holds human, AI and mixed texts from MELD-eval. `test_meld.ipynb` checks that the per-token path matches `Scorer.score`, and that AI samples outscore human ones with no human highlight. It then shows the mixed sample's highlight.

## Run it on Kaio

On a [Kaio](https://kaion5.com) job, a batch runs on a cloud GPU and the same reports come back. The job uploads only the code (`.kaioignore`). The documents go up once as a Kaio dataset, stored in your Kaio project, and the job downloads the pinned weights itself with your Hugging Face token.

```bash
echo "HF_TOKEN=hf_..." > .env              # a read token from the account with model access; git and Kaio leave .env out
kaio datasets upload submissions ./submissions
kaio run . -e score.py -i ml.g4dn.xlarge --max-hours 0.5 -d submissions   --env INPUT=datasets/submissions --env-file .env -n meld-score-submissions
kaio download <job> results/               # results/out/: results.csv, plus a JSON and an HTML report per document
```

Tested on 20 November 2026 with `samples/` as the dataset, on one T4: 5.4 minutes from submitting to the reports, for $0.06. The runtime took a minute to start, the requirements 49 seconds, the weights 2 minutes to download and load, and the 8 files 3 seconds to score. The reports matched a local run exactly.

## Credits

Licences:
- This repo's code: MIT, see `LICENSE`
- Paper: CC BY 4.0
- MELD code: MIT, © The MELD Authors
- Weights: MIT, per the model card
- MELD-eval: CC BY 4.0. `samples/` copies texts unchanged; `reference/` joins them into documents
- Ettin (Weller et al.): MIT
- DACTYL (Thorat and Caines): MIT. `study/` quotes short phrases and sentences from its test split

If you use this repo, cite MELD:

```bibtex
@misc{li2026meld,
  title         = {{MELD}: Multi-Task Equilibrated Learning Detector for {AI}-Generated Text},
  author        = {Li, Chenjun and Wan, Cheng and Chen, Haomiao and Paetzold, Johannes C.},
  year          = {2026},
  eprint        = {2605.06903},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2605.06903}
}
```
