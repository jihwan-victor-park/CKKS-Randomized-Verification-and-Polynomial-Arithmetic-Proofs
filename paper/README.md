# Paper draft: CipherSearch v3

`main.pdf` is an **editable draft for Victor to review and revise**. It is not a submission.

## Build

```bash
.venv/bin/python benchmarks/v3_figures.py     # figures/ and tables/exposure.tex
.venv/bin/python paper/make_numbers.py        # tables/numbers.tex and the results tables
cd paper && tectonic -X compile main.tex      # Tectonic 0.17 (Homebrew)
```

## Rules this draft follows

- **No number is typed by hand.** Every experimental value is a `\V...` macro written by `make_numbers.py` from `results/`. The few fixed inputs are network assumptions (marked ASSUMED) and cited prices (in `src/ciphersearch/agent/costs.py`). To check a sentence, find its macro in `tables/numbers.tex`, then the line of `make_numbers.py` that computes it.
- **Measured vs modelled.** Loopback latency, CPU time, bytes, quality and audit outcomes are measured. WAN latency, every dollar amount and every whole-day policy total are modelled, and are labelled that way in the text and captions.
- **Superseded runs** are kept and explained in `results/v3/raw/other_runs/README.md`.

## For Victor before submission

1. `sections/01_introduction.tex`, §1.1: rewrite the motivation in your own words. It uses only what you described: VC, ML engineering with MCP tools, Yale SOM research, and everyday AI use.
2. `sections/13_ai_disclosure.tex`: the bracketed paragraph must be written by you, and the statement must match the course policy.
3. Length: about 15 pages of body text, against the suggested 10–12. Possible cuts: §2 detail, §9, §10 (move to the appendix).
4. `references.bib`: entries carry notes on how each was verified. Kushilevitz–Ostrovsky and Freivalds were confirmed via secondary sources only. Cascudo et al. is cited by venue. Price sources are third-party trackers accessed 2026-12-11.

## Layout

`main.tex`, `sections/` (01–13), `appendix/` (soundness analysis, reproducibility, extra figures), `figures/` (vector PDF), `tables/` (generated), `references.bib`, `make_numbers.py`.
