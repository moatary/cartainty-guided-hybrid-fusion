# Certainty-guided hybrid fusion for multimodal emotion and sentiment recognition

Code, analysis and paper for *"Certainty-Guided Hybrid Fusion for Multimodal Emotion and Sentiment Recognition"*:
Feature Reinforcement (FR), Decision-Guided Modality Attention (DGMA), Least-Squares decision Fusion (LSF) and
Fuzzy Decision Fusion (FDF) on top of MulT / Bi-Query MulT. The repository contains **only the code behind the
figures of the paper**; unrelated experiments of the original research code base were removed.

* Website (interactive figures + paper PDF): `https://<user>.github.io/<repo>/` (created automatically, see *Publishing*)
* Paper sources: `paper/` - figures: `paper/figures/`, tables: `paper/tables_*.tex`

## Repository layout

| Folder / file | Content |
|---|---|
| `models/`, `layers/`, `utils/`, `dataset/`, `preprocessor/`, `optimizer/`, `run.py` | cleaned and commented model code (training and evaluation) |
| `config/` | six ready-to-run configs (baselines, FR, DGMA, FDF) |
| `fusion/least_squares_fusion.py` | LSF reference implementation with a synthetic self-test |
| `analysis/` | log parsing, statistics, hypothesis tests, table and figure generation (`run_all.sh`) |
| `analysis/data/` | parsed logs of all runs (`all_runs.csv` ...), so every table/plot is reproducible without the raw logs |
| `paper/` | LaTeX sources, generated tables, figures, compiled PDF |
| `docs/` | GitHub Pages site (`index.html` = interactive figures, `main.pdf`) |
| `.github/workflows/` | CI (syntax, self-test, tables reproduce) and automatic Pages deployment |

## Mapping paper -> code

| Paper element | Code |
|---|---|
| Baseline MulT | `models/MULT.py`, `config/baseline_mult.ini` |
| Baseline Bi-Query MulT (BQ-MulT) | `models/MULT11_BiQueryCrossmdl_queryMulLSTMnonlin.py`, `layers/realnn/*multiquery*` |
| WoW-LSTM BQ-MulT (weights of attention weights) | `models/MULT012_WoWlstm.py`, `layers/realnn/transformer_WoW.py`, `layers/realnn/multihead_WoW_attention.py` |
| **FR** - Feature Reinforcement (Fig. 1), stand-alone scalers | `models/MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn.py`, `config/fig1_fr_standalone.ini` (data-dependent scalers `MULT15` are not included) |
| **DGMA** - Decision-Guided Modality Attention (Fig. 2; Eq. 2) | `models/MULT17_MqCmWN_PostMultiDcsnAttntn.py` (`modality_prioritizer_case` = insertion site, `metric_type` = reliability measure, `loss_spec`, `out_spec`), measures in `utils/necessary_functions.py`, `config/fig2_*.ini` |
| **LSF** - Least-Squares decision Fusion (Fig. 3) | `fusion/least_squares_fusion.py` (**reference re-implementation**, not the code that produced the decision-tree numbers of the paper) |
| **FDF** - Fuzzy Decision Fusion (Fig. 4; fidelity-measures table) | `models/MULT17_MqCmWN_PostMultiDcsnAttntn1F.py` (`out_spec = fuzzy`, `enabled_grp*`, `tunable_num_of_memberships_grp*`, `prioritized_membershipgroup`), `config/fig4_fdf_fuzzy.ini` |
| Metric (mean one-vs-rest accuracy, per-class F1) | `utils/evaluation.py` |

Not included: the early prototypes (MULT2-10, MULT8/9 "LSTM-query" variants), the embedding-chapter code and the CMU-MOSI/MOSEI readers.

## Reproduce the paper's statistics, tables and figures (no GPU, no raw data)

```bash
pip install numpy pandas scipy
bash analysis/run_all.sh                  # statistics, hypothesis tests, paper/tables_*.tex, paper/plots.html, docs/index.html
bash analysis/run_all.sh /path/to/results # same, but first re-parses the raw result .txt files
RENDER=1 bash analysis/run_all.sh         # additionally renders the nine PNG figures (pip install playwright; playwright install chromium)
```

## Train / evaluate a model

```bash
pip install -r requirements.txt
# edit pickle_dir_path and wordvec_path in the config (IEMOCAP pickles of the MulT release + GloVe 840B 300d)
python run.py -config config/baseline_bqmult.ini
python run.py -config config/fig2_dgma_precrssmdl_max.ini
python run.py -config config/fig4_fdf_fuzzy.ini
python fusion/least_squares_fusion.py     # synthetic self-test of LSF
```
All configs use the best hyper-parameters of the search (3 layers, 9 heads, lr 0.003, embedding dropout 0.2, clip 0.6), 30 epochs, seed 112.

## Publishing (fully automatic)

```bash
gh auth login                                   # once (or: export GITHUB_TOKEN=...)
bash publish_to_github.sh <github-user> <repo-name> public
```
The script writes the repository URL into the paper, commits, creates the repository, pushes and switches GitHub Pages to
*GitHub Actions*. The workflow `pages.yml` then publishes `docs/` at `https://<user>.github.io/<repo>/` (interactive
figures at the root, paper at `/main.pdf`); `ci.yml` checks the code and that the analysis reproduces the committed tables.
Dry run without network: `DRY_RUN=1 bash publish_to_github.sh me my-repo`.

## Caveats
* The metric is the mean of four binary (one-vs-rest) accuracies; an all-negative predictor already scores about 0.75.
* Most numbers come from single runs per configuration (different hyper-parameters), not from repeated seeds; p-values are descriptive.
* Some reliability measures (`fmeanoftopvalues*`) are aliased to `std` in this implementation (see the paper).
* The cleaned model code was syntax-checked and its imports verified, but it could not be trained end-to-end in the environment where it was cleaned.
  Run one config before relying on it. The analysis pipeline *was* executed and reproduces the paper's tables exactly from the raw logs.
