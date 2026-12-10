# When Can Learned Policies Replace Search? — code and data

Code and data for the manuscript

> Byounghwa Lee, Sehyeong Kang, Inho Hong. *When Can Learned Policies Replace Search? Training Budget and
> Inference Cost in Constrained Graph Rewiring.* Submitted to *Machine Learning* (Springer), 2026.

The task: degree-preserving double-edge swaps must bring five structural metrics of a graph (mean local clustering,
mean shortest-path length, modularity, normalized spectral gap, degree assortativity) into tolerance bands at once.
The repository contains the code that produced every reported result (learners, greedy and beam search, the matched
protocol, the training-budget study, the analyses) and the result files from which the paper's numbers, tables and
figures are generated.

## Contents

| path | what it is |
|---|---|
| `direction5/mlj/` | harness: protocol, target and start-graph streams, oracle, `CODE_VERSION` (`mlj/provenance.py`) |
| `direction5/mlj_stage2` … `mlj_stage7`, `mlj_stage5x`, `mlj_stage5r`, `mlj_stage5xr`, `mlj_poolfeas`, `mlj_tretrain`, `mlj_ops` | experiment producers (`*_run.py`) and analyses (`analysis.py`, `reanalysis.py`) of each study |
| `direction5/*.py`, `src/chdgn/`, `poc/`, `direction0`–`direction4` | shared metric code and earlier modules that the producers import; they are part of the `CODE_VERSION` hash |
| `direction5/paper_autofill/` | turns result files into the LaTeX macros and tables of the paper (`s4_macros.py`, `or_s4_tables.py`, `derive_*.py`) |
| `direction5/paper_MLJ/figures/` | figure scripts (`figstyle.py` holds the shared style) |
| `direction5/paper_MLJ/auto/` | the generated macro and table files as used in the submitted manuscript (for comparison) |
| `direction5/real_networks/` | download and preprocessing scripts for the real networks (data not redistributed) |
| `data/results_*.tar.xz` | result files: per-run `targets.csv` / `bands.csv` / `train.csv` / `timing.csv`, run manifests and bundles, analysis outputs |
| `data/bank_*.tar.xz` | evaluation and training target banks of the benchmark cell (seeds 0–19) and of the held-out seeds |

Per-step trajectories, model checkpoints and the target banks of the other cells are not included because of their size
(about 14 GB). The banks are deterministic functions of the seed and are rebuilt by the producers when missing; the
models are retrained by the producers.

## Installation

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
scripts/unpack_data.sh          # checks CHECKSUMS.sha256, then unpacks data/ into direction5/results/
```

Everything runs on CPU. Set `OMP_NUM_THREADS=1` (and the MKL/OpenBLAS equivalents) when running many jobs in parallel;
the reported timings use one thread per job.

## Regenerating the paper's numbers, tables and figures

From `direction5/` after unpacking the data:

```bash
python paper_autofill/s4_macros.py        # -> paper_MLJ/auto/auto_s4.tex (+ auto_s4_keys.csv: source file and row of every number)
python paper_autofill/or_s4_tables.py     # -> paper_MLJ/auto/or_s4_*.tex (tables of Online Resource 1)
cd paper_MLJ/figures && for f in fig_*.py; do python "$f"; done
```

`auto_s4_keys.csv` maps every macro to the result file and row it was read from. The files in
`direction5/paper_MLJ/auto/` of this repository are the ones used in the manuscript, so the regenerated files can be
compared byte for byte. The `derive_*.py` scripts recompute derived tables (for example the pooled 40-seed estimates,
`derive_pooled40.py`, or the crossover by training budget, `derive_kstar_budget.py`) from the per-run files; their outputs
are already included in the result archives.

## Rerunning an experiment (example)

Every run writes `<prefix>_targets.csv`, `_bands.csv`, `_timing.csv`, `_manifest.json` and `_bundle.json`; the bundle
records `CODE_VERSION` and the sha256 of every file of the run. Example: the held-out-seed evaluation of tight DAgger with
four times the training targets for one seed (training plus evaluation; several CPU-days at N = 200):

```bash
cd direction5
python -m mlj_stage5x.fresh_run arm --seed 81000 --arm dagger_tight_D4 \
       --out-prefix results/mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed81000_rerun
```

A cheaper check is a search arm, e.g. `--arm wgreedy_K6` (minutes). The analyses of a study are run with
`python -m <package>.analysis <experiment> --registry <registry json> --out-prefix <prefix>`; the registries used for the
paper are in the result archives (`*_registry.json`).

## Code version and checksums

* The result files in `data/` record `CODE_VERSION = src-sha256:463bca98d4259e88881d3ce8198e6daa709260d966b11853765e71cfe0850c55`,
  a content hash over the source files listed in `direction5/mlj/provenance.py`, and a producer digest per study package
  (`common.source_digest()`).
* A few lines that referred to another repository were edited before publication. The source hash computed from this
  repository therefore differs from the recorded `CODE_VERSION`, and the bundle validation in the study analyses
  (`validate_bundle`) does not pass on it (use the analyses' `--no-validate` option where it exists). Regenerating the
  paper's macros, tables and figures does not validate bundles and reproduces the files in `direction5/paper_MLJ/auto/` exactly.
* `CHECKSUMS.sha256` lists the sha256 of every file in `data/`; `sha256sum -c CHECKSUMS.sha256` verifies them.
* In ten seed-registry files (`*_seedreg_*`, `mlj_s1_r_mlj_s1_registry.json`, `mlj_s1_r_mlj_s1_p1_registry.json`)
  absolute local paths were replaced by `<REPO>`, `<NAS>` or `<HOME>`; their recorded hashes therefore no longer match.
  No analysis reads those paths. Run manifests record the host name of the machine that ran each job.

## Real networks

The real networks are not redistributed. First save the Netzschleuder catalogue
(`https://networks.skewed.de/api/nets?full=True`) as `direction5/real_networks/nz_full.json`; then
`direction5/real_networks/download_realnets.py` fetches the networks from their public
sources (Netzschleuder, SNAP, Mark Newman's network data, KONECT, the Copenhagen Networks Study on figshare) and applies
the preprocessing used in the paper (undirected, simple, largest connected component); `licenses.csv` lists each source
and the citation to use. Please follow the terms of each source.

## Licence

Code: MIT (`LICENSE`). Data in `data/`: CC BY 4.0 (`DATA_LICENSE`).

## Citation

```bibtex
@unpublished{lee2026learnedpolicies,
  title  = {When Can Learned Policies Replace Search? Training Budget and Inference Cost in Constrained Graph Rewiring},
  author = {Lee, Byounghwa and Kang, Sehyeong and Hong, Inho},
  year   = {2026},
  note   = {Under review}
}
```
