# When Can Learned Policies Replace Search? — code and data

Code and data for the manuscript

> Byounghwa Lee, Sehyeong Kang, Inho Hong. *When Can Learned Policies Replace Search? Training Budget and
> Inference Cost in Constrained Graph Rewiring.* Manuscript prepared for *Machine Learning* (Springer), 2026.

The task: degree-preserving double-edge swaps must bring five structural metrics of a graph (mean local clustering,
mean shortest-path length, modularity, normalized spectral gap, degree assortativity) into tolerance bands at once.
The repository contains the code of the study (learners, greedy and beam search, the matched protocol, the
training-budget study, the analyses) and the result files from which the paper's numbers, tables and figures are
generated. What is missing is listed under "Not included".

## Contents

| path | what it is |
|---|---|
| `direction5/mlj/` | harness: protocol, target and start-graph streams, oracle, `CODE_VERSION` (`mlj/provenance.py`) |
| `direction5/mlj_stage2` … `mlj_stage7`, `mlj_stage5x`, `mlj_stage5r`, `mlj_stage5xr`, `mlj_poolfeas`, `mlj_tretrain`, `mlj_ops` | experiment producers (`*_run.py`) and analyses (`analysis.py`, `reanalysis.py`) of each study |
| `direction5/*.py`, `src/chdgn/`, `poc/`, `direction0`–`direction4` | shared metric code and earlier modules that the producers import; they are part of the `CODE_VERSION` hash |
| `direction5/paper_autofill/` | turns result files into the LaTeX macros and tables of the paper (`s4_macros.py`, `or_s4_tables.py`, `derive_*.py`) |
| `direction5/paper_MLJ/figures/` | figure scripts (`figstyle.py` holds the shared style) |
| `direction5/paper_MLJ/auto/` | the generated macro and table files as used in the manuscript (for comparison) |
| `direction5/theory/` | scripts that check the theoretical statements, with their expected output (`expected_output.txt`) |
| `direction5/dmgg_native/` | settings and per-trial outcomes of the check of the released DMGG code on its own task |
| `direction5/real_networks/` | download and preprocessing scripts for the real networks (edge lists not redistributed), the metric values of the 17 networks (`network_stats.csv`), and `survey/`: the metric values of 396 real networks used to place the tolerances, with the scripts |
| `scripts/` | `unpack_data.sh`; `start_graphs.py` (reads and checks the compact start-graph sets); `release_run.py` (runs an analysis on the released files, see below) |
| `data/results_misc`, `results_mlj_*.tar.xz` | matched protocol: per-run `targets.csv` / `bands.csv` / `train.csv` / `timing.csv`, run manifests and bundles, analysis outputs |
| `data/results_manifests.tar.xz` | matched protocol: 117 further run manifests that the bundles refer to |
| `data/results_run_records.tar.xz` | matched protocol, further per-run records: training logs, label-contrast and shared-state analyses, certificate and start-graph descriptions, family bands, cost curves, oracle checks, selection and calibration records |
| `data/results_search_records.tar.xz` | witness-search chain records (swap paths, hit graphs, temperatures) of the benchmark cell, the grid and the target families, their rescoring, the constructive-control populations, and the replays of the pool-feasibility chains |
| `data/results_trajectories_subset.tar.xz` | the per-step trajectories (random order and W-greedy K=6 of the matched protocol, tight DAgger D4; 20 seeds) and the shared-state banks that the released scripts read |
| `data/results_per_method.tar.xz` | per-method protocol (`exp_d5_*`, `exp_d4_*` and the preliminary studies `exp_d0_*`–`exp_d3_*`): raw, per-seed and summary CSVs, including the mixed-family and leave-one-family-out target sets (`exp_d5_14_feaspool_*.csv`), the action-set, solver-union and router results, and the candidate-scalar measurements of Sect. S1 (`new_metrics_corr.csv`) |
| `data/results_downstream.tar.xz` | per-graph outputs, rung ladders and summaries of the downstream demonstration (`exp_d5_60_downstream.py`) |
| `data/results_mlj_s7.tar.xz` | inputs and outputs of the later analyses (screened search on the family and grid cells, local-metric order (exact clustering and assortativity), top-k recall, timing, grid summaries, exact sign counts); it also holds updated versions of seven files of `results_misc` and `results_mlj_s5x`, which it replaces when unpacked |
| `data/bank_*.tar.xz` | evaluation and training target banks of the benchmark cell (seeds 0–19) and of the held-out seeds: targets, start graphs, random-generator states |
| `data/start_graphs_eval.tar.xz`, `start_graphs_eval_n2000.tar.xz` | evaluation targets and start graphs of the other matched-protocol cells in compact form: size-by-degree grid, target families, degree sequences of real networks, oracle comparison; also the bank of the pool-feasibility study |
| `data/start_graphs_train.tar.xz` | training targets of these cells and of the training-budget studies; start graphs are included for the base training sets; the fresh-seed training banks are in `data/bank_g0bank_r_mlj_s5x_fresh.tar.xz`; for the other additional sets only hashes are given |

**Target banks.** Targets are drawn from seeds. The start graphs are not reproducible from the seeds, because later stages
of the generator use unseeded random numbers (`direction5/mlj/protocol.py`), so seeds alone cannot recover the exact start graphs; the archives include the matched evaluation starts and the training starts listed above. The compact sets
keep the target, the graph with its neighbour order, and the hashes of the original bank entry; the random-generator
states of the original bank files are omitted. Most producers of the benchmark cell build a missing bank anew, with the same
targets and other start graphs; others, such as `mlj_stage5x/fresh_run.py`, stop when the bank is missing.

**Not included:** the third-party DMGG code, the generator of five table files (see below), all other per-step trajectories (for the training episode-length study `mlj_tr` the aggregates are
included), all model checkpoints and the training examples, and the start graphs of the additional training sets other than the released fresh-seed training banks. For sets without stored graphs, the target values and graph hashes do not suffice to reconstruct the exact starts.

**Two protocols.** Result files named `mlj_*` belong to the matched protocol and carry the provenance described under
"Code version and checksums". Files named `exp_d*` belong to the per-method protocol; most record the
experiment, tag, seed and main settings in their columns, but the columns differ between studies (for example,
`exp_d5_39_r5full_raw.csv` and `exp_d5_60_raw.csv` hold fewer, and summary files hold averages). They have no checksums of
inputs and models. Under this protocol each method builds its own start graph from the shared target and seed; the start
graphs were not stored and can differ between methods.

### Scripts and result files of the per-method protocol

The script `direction5/exp_d5_<n>_*.py` writes `exp_d5_<n>_*.csv`. Main ones:

| prefix | content |
|---|---|
| `exp_d5_13`, `exp_d5_28`, `exp_d5_49`, `exp_d5_57` | unified 10-seed benchmark; its statistics, multiple-comparison correction and seed-level tests |
| `exp_d5_19`, `exp_d5_18`, `exp_d5_43` | regime grid over size, mean degree and target family; scale studies |
| `exp_d5_14`, `exp_d5_40`, `exp_d5_56` | target families and target sets; leave-one-family-out, and the variant with own degree sequences |
| `exp_d5_20`, `exp_d5_25`, `exp_d5_48` | real-network targets, real degree sequences, warm-start control |
| `exp_d5_12`, `exp_d5_47` | metric subsets (ablation; all 31 subsets) |
| `exp_d5_16` | action sets: swap, rewiring, edge addition and deletion |
| `exp_d5_39`, `exp_d5_51`, `exp_d5_64` | solver union, certificate partition, large-budget annealing on unreached targets |
| `exp_d5_30` | pre-search router (`exp_d5_30_uni_*`) |
| `exp_d5_38`, `exp_d5_63`, `exp_d5_35` | tolerance profiles (the runs of `exp_d5_63` are merged into `exp_d5_38_*`), loose bands |
| `exp_d5_42`, `exp_d5_65`, `exp_d5_29`, `exp_d5_6`, `exp_d5_61`, `exp_d5_34` | equal-call comparison, screen-then-verify, gap recovery and cost, evaluation horizon, predictability by horizon |
| `exp_d5_10`, `exp_d5_11`, `exp_d5_21`, `exp_d5_50`, `exp_d5_59` | samplers, learned generator, dK null models, ERGM (`exp_d5_59_gwesp.R`) |
| `exp_d5_2`, `exp_d5_3`, `exp_d5_5`, `exp_d5_8`, `exp_d5_24`, `exp_d5_27`/`46`, `exp_d5_36`, `exp_d5_37`, `exp_d5_45` | beam distillation, surrogate MPC, value-guided beam, divergent paradigms, evolved scorers, dynamic features, GFlowNet variants, factorized policy |
| `exp_d5_26`, `exp_d5_32`, `exp_d5_58`, `exp_d5_33`, `exp_d5_55`, `exp_d5_66`, `exp_d5_62` | model and data scaling, candidate collisions, label noise |
| `exp_d5_60` | downstream demonstration (`results_downstream.tar.xz`) |

**Splits of the family target sets.** `exp_d5_14_feaspool_mix3.csv` holds the mixed-family set: training targets are drawn
from the first half of the rows and evaluation targets from the second half, with the seed of the run
(`sample_targets` in `d5_targets.py`). The leave-one-family-out sets have one file per family
(`exp_d5_14_feaspool_lofo_*.csv`); each fold evaluates on one family and trains on the others (`exp_d5_40_lofo.py`). The
file `exp_d5_14_feaspool_lofo_feas_soft_rgg.csv` is empty (one blank line), so with the feasibility filter each fold trains
on one family: 9 Holme-Kim targets for the SBM fold and 24 SBM targets for the Holme-Kim fold. The filter-free variant
(`exp_d5_56_pool_*.csv`) trains on 12 targets from each of two families.

## Installation

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
scripts/unpack_data.sh          # checks CHECKSUMS.sha256, then unpacks data/ into direction5/results/
```

The table and figure regeneration steps below run on CPU with the supplied results. Repeating auxiliary experiments can require additional software or hardware: the model-generation stage of the EoH experiment used a GPU, and the ERGM analysis requires an R installation. Set `OMP_NUM_THREADS=1` (and the MKL/OpenBLAS equivalents) when running many jobs in parallel;
the reported timings use one thread per job.

## Regenerating the paper's numbers, tables and figures

From `direction5/` after unpacking the data:

```bash
python paper_autofill/s4_macros.py        # -> paper_MLJ/auto/auto_s4.tex (+ auto_s4_keys.csv: source file and row of every number)
python paper_autofill/or_s4_tables.py     # -> paper_MLJ/auto/or_s4_*.tex (tables of Online Resource 1)
python paper_autofill/derive_rank_narrowing.py  # -> paper_MLJ/auto/auto_narrow.tex (change of the learned-order gain from k=2 to k=4)
cd paper_MLJ/figures && for f in fig_*.py; do python "$f"; done
```

`auto_s4_keys.csv` maps every macro to the result file and row it was read from. A row number counts the header as row 1; row 0 marks a value derived from several rows of the named file (a count, mean or sum) or read from a JSON file. The files in
`direction5/paper_MLJ/auto/` of this repository are the ones used in the manuscript, so the regenerated files can be
compared byte for byte. Exceptions: `auto_macros.tex`, `auto_flags.tex`, `auto_grid_tight.tex`, `auto_grid_witness.tex`,
`auto_poolfeas.tex` and `auto_netfig.tex` are released as generated files; the first five without their generator, which
reads the tables `mlj_s3_*` and `mlj_pf_*` of the archives, and `auto_netfig.tex` is written by `fig_example_net.py`.

The `derive_*.py` scripts (run from `direction5/`) recompute derived tables from the per-run files; their outputs are
already in the archives.

| from the released files | command |
|---|---|
| runs as it is | `PYTHONPATH=. python paper_autofill/derive_<name>.py` for `b1`, `bud20`, `constructive`, `exact_signs_s4`, `grid_span`, `gridb_frozen`, `gridb_summary`, `kstar_budget`, `local_cpu`, `pooled40`, `ppotune`, `rev2`, `screen_ctrl`, `screen_vs_search`, `sv`, `svb_sym`, `tightcurrent`, `witness`, `witness_k32` |
| runs after its old output is removed (it refuses to overwrite) | `finalstate` (`results/mlj_s5_r_mlj_s5_finalstate.csv`), `teacher` (`..._teacher_steps.csv`), `tolscale` (`..._tolscale.csv`) |
| needs the wrapper, because it validates bundles that list files outside the release | `python ../scripts/release_run.py paper_autofill/derive_svfresh.py`, `.../derive_top1_chance.py`, `.../derive_exact_signs_s5.py --parts sat c61 s6a s6c r10 realb c1 sv` |
| needs files that are not in the release | `derive_tretrain.py` and the part `tr` of `derive_exact_signs_s5.py` (trajectories of the training episode-length study) |

`release_run.py` does not change the analysis. It replaces the bundle validation by a check that every listed file that is
present has the recorded sha256 (it stops otherwise, except for the redacted seed registries named below), and counts the
files that are absent. All figure scripts run from the released files.

Rerunning `derive_exact_signs_s5.py` with `--parts` keeps all rows but moves the recomputed ones to the end of its output,
which changes the file hash quoted in a comment of `auto_s4.tex`. Provenance files (`*provenance.json`) record the time of
the run and change with every run.

Per-method protocol: `exp_d5_28_stats.py`, `exp_d5_29_costrecovery.py`, `exp_d5_49_multicomp.py` and
`exp_d5_57_hierstats.py` recompute the statistics from the released raw files. Two of the stored outputs use fewer seeds
than the raw files hold: the regime-grid rows of `exp_d5_28_stats.csv` use seeds 0–3 (raw: 0–9) and the spectral-tight rows
of `exp_d5_57_hierstats.csv` seeds 0–9 (raw: 0–19); a rerun uses all seeds. All comparisons of a
script draw from one random stream, so in a rerun the bootstrap intervals of later comparisons also change slightly.

## Checking the theoretical statements

```bash
cd direction5/theory
python verify_exact_partitions_and_deltar.py   # exclusion bound on the 995 connected atlas graphs, all 771,016 partitions
                                               # into two or more communities;
                                               # assortativity increment on 6,405 swaps; two small counterexamples
python verify_bound_cnm.py                     # bound with CNM modularity: 994 atlas graphs and 17 real networks
python verify_theory.py                        # gadget: marked-ball isomorphism, cut and spectral gap, 20 random scorers
python verify_theory.py --sweep                # ratio of spectral gaps for n = 100, 200, 400
python verify_lemma_conduct.py                 # conductance of the small gadget, all 2^20 vertex subsets
```

The expected output is in `expected_output.txt`. Each script takes seconds to a few minutes.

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

* The bundle of a matched-protocol run (`mlj_*_bundle.json`) lists the sha256 of the files written by that run, among them
  model checkpoints and trajectories that are not in the release, and the oracle identifier; the manifest adds the
  configuration and the digests of the target-bank entries.
* These bundles and manifests record `CODE_VERSION = src-sha256:463bca98d4259e88881d3ce8198e6daa709260d966b11853765e71cfe0850c55`,
  a content hash over the source files listed in `direction5/mlj/provenance.py`, and a producer digest per study package
  (`common.source_digest()`).
* Comments and messages in the code were shortened for publication, and code that only wrote text summaries was
  removed; the computations are unchanged. The functions whose source text enters the oracle identifier were left as
  they were. The source hash computed from this repository therefore differs from the recorded `CODE_VERSION`, and the
  bundle validation in the study analyses (`validate_bundle`) does not pass on it (use the analyses' `--no-validate`
  option where it exists, or `scripts/release_run.py`). Regenerating the paper's macros, tables and figures does not
  validate bundles and reproduces the files in `direction5/paper_MLJ/auto/` exactly.
* `CHECKSUMS.sha256` lists the sha256 of every file in `data/`; `sha256sum -c CHECKSUMS.sha256` verifies them.
* In ten seed-registry files (`*_seedreg_*`, `mlj_s1_r_mlj_s1_registry.json`, `mlj_s1_r_mlj_s1_p1_registry.json`)
  absolute local paths were replaced by `<REPO>`, `<NAS>` or `<HOME>`; their recorded hashes therefore no longer match.
  No analysis reads those paths. Run manifests record the host name of the machine that ran each job.

## Real networks

The real networks are not redistributed. First save the Netzschleuder catalogue
(`https://networks.skewed.de/api/nets?full=True`) as `direction5/real_networks/nz_full.json`; then
`direction5/real_networks/download_realnets.py` fetches the 17 networks from Netzschleuder
(https://networks.skewed.de) and applies the preprocessing used in the paper (undirected, simple, largest connected component);
`licenses.csv` lists the original provider of each network (SNAP, Mark Newman's network data, KONECT, the Copenhagen
Networks Study and others) and the citation to use. Please follow the terms of each provider.

## Licence

Code: MIT (`LICENSE`). Data generated by the authors (the archives in `data/`, the generated tables, and the metric
values in `direction5/real_networks/`): CC BY 4.0 (`DATA_LICENSE`). The real networks themselves are not redistributed and
remain under the terms of their providers.

## Citation

```bibtex
@unpublished{lee2026learnedpolicies,
  title  = {When Can Learned Policies Replace Search? Training Budget and Inference Cost in Constrained Graph Rewiring},
  author = {Lee, Byounghwa and Kang, Sehyeong and Hong, Inho},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```
