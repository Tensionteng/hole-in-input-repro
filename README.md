# hole-in-input-repro

Reproduction package for **"Do Time Series Foundation Models Use Imputed Values?"**
(ICLR 2027).

The paper studies the *missingness interface* of time series foundation models
(TSFMs): what a model actually reads at a declared missing position, why that
choice bounds what any imputation can achieve, and how a short
continued-pretraining (CPT) recipe restores the use of repaired values.

## What you can do with this package

1. **Verify every reported number** against the stored experiment results.
   The verifier scripts recompute each printed quantity from the raw result
   JSONs and assert the paper's value:
   ```bash
   cd experiments
   python verify_paper_numbers_v2.py   # 95 checks, writes claims_late_rounds.json
   python verify_main_text.py
   python verify_appendix.py
   python audit_prose_numbers.py        # lists prose numerals not covered by a claim
   ```
   Two checks read the GIFT-Eval corpus itself (the 305M point count and the
   kdd_cup NaN share) and report "not recomputable" until `data/gifteval` is
   fetched with the scripts in `data/`; all other checks run from the stored
   results alone.
2. **Regenerate every paper figure and table** from the stored results:
   `paper/iclr2026/figures/make_*.py` read the result files under
   `experiments/` and emit the LaTeX/PDF assets used in the manuscript.
3. **Rerun the evaluations.** Each round directory (`experiments/s*`) keeps its
   run/eval scripts and DESIGN/notes. Corpora are external (GIFT-Eval,
   Monash/UTSD classics, Penmanshiel, METR-LA); fetch/prep scripts live in
   `data/` and in the rounds' notes. Stock checkpoints come from the official
   HF repos (amazon/chronos-bolt-*, amazon/chronos-2, Salesforce/moirai-2.0-R-small,
   and the other families surveyed in the paper).
4. **Rerun the training.** The CPT retrofit, the +5k no-missingness control,
   the within-family factorial arms and the trust-arena arms are trained by
   scripts in `s45_pretrain`, `s60_c2retrofit`, `s61_m2retrofit`,
   `s65_fairbudget`, `s69_arena`. Trained checkpoints are published at
   **[tensionteng/hole-in-input-ckpts](https://huggingface.co/tensionteng/hole-in-input-ckpts)**;
   see `ckpts/README.md` for the inventory. The headline WiSE-FT arms can also
   be synthesized locally as `0.5 * CPT + 0.5 * stock`.
5. **Inspect additional controlled evaluations.** These are integrated into
   the corresponding experiment rounds:
   - `experiments/s45_pretrain/matched_cpt/` — three native/dual CPT pairs,
     paired cells, GIFT comparisons and an own-clean aggregation script.
   - `experiments/s05_characterization/exact_count/` and
     `experiments/s70_rcprobe/exact_count/` — exact-count forecast and
     encoder-probe controls.
   - `experiments/s37_capbreadth/full_channel/` — full-channel frozen-adapter
     evaluation; fixed 44-cell normalization summaries are in the parent round.
   - `experiments/s64_bench3/recorded_gap/` — same-fill, native-path and
     validation-selected recorded-gap comparisons with uncertainty outputs.
   - `experiments/s42_end2end/final_cpt/` — final-CPT SAITS/BRITS training and
     identical-fill forecaster evaluation.

## Layout

- `experiments/` — experiment rounds: run/eval scripts, DESIGN/notes,
  and stored result JSONs. Round names are import paths: scripts use
  `sys.path.insert` with these exact relative names, so keep the layout and
  run scripts from the round or `experiments/` root. Exploratory rounds that
  no paper claim, verifier or figure references (s08, s17, s18, s21, s23,
  s24, s43, s44) are omitted.
  - Audit spine: `verify_*.py`, `audit_prose_numbers.py`, `find_number.py`,
    `claims_*.json` (values the verifiers assert).
  - `manifest.json` (repo root) maps each paper claim to its source
    checkpoint, result JSON and generator/verifier.
- `data/` — dataset fetch/prep scripts only (no corpora in git).
- `paper/iclr2026/figures/` — figure/table generators plus
  `dataset_counts.json` and `counts.tex`, so the audit scripts run unmodified.
- `ckpts/README.md` — trained-checkpoint inventory on Hugging Face, stock
  sources, and the WiSE-FT reconstruction recipe.

## Results policy

- Historical result JSONs above 8 MB have per-window arrays stripped so that
  every file stays browsable; their reported aggregates are preserved. Where
  original arrays are unavailable, the notes distinguish later controlled
  replays from historical runs rather than treating them as recovered output.
- The controlled-evaluation directories listed above retain saved per-window
  errors and window/channel identities where available. They do not include
  input datasets, training corpora, model weights or optimizer states.
- `experiments/s20_textprompt/s20_results.json` (236 MB) is excluded from git
  via `.gitignore`; it is not referenced by any paper claim.
- `s07_component_attrib` keeps its full per-window arrays (44 MB, kept by
  decision).

## Environment

`requirements.txt` (torch 2.6.0+cu124, transformers 5.14.1,
chronos-forecasting 2.3.1, gluonts 0.17.0, ...). Training used 8xA800;
most evaluation scripts run on a single GPU.

## License

Apache License 2.0 (see `LICENSE`). Trained checkpoints are derived from
publicly released weights (Chronos: Apache-2.0; Moirai: Apache-2.0); their
notices travel with the checkpoint repos.
