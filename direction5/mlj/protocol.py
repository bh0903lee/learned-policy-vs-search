"""
mlj/protocol.py — S0-1 common harness (plan direction5/journal_MLJ/실험계획_v2_1109.md §3 S0-1).

What this module provides (all NEW code; legacy modules are imported, never edited):
  1. G0 bank      : per (seed, split, target_id) the target vector, the warm-start G0 (node + adjacency INSERTION
                    order, so legacy candidate sampling over list(G.edges()) is reproducible), sha1 hashes, degree
                    sequence, and the global python/numpy RNG states right after the legacy warm start. Built ONCE with
                    the ORIGINAL TOL through the unmodified base.SwapEnv._start, then only loaded.
                    Why a bank is required: the legacy warm start is NOT a function of its seed (chdgn stages use
                    unseeded random.Random()/np.random.default_rng(), and scipy>=1.15 eigsh draws a fresh OS-entropy
                    start vector when rng=None), so "same seed -> same G0" never held.
  2. BankEnv      : base.SwapEnv subclass whose _start returns the stored G0 (hash-checked) and, for the stored warm
                    seed, restores the stored post-warm-start RNG states (= exactly what legacy _start leaves behind).
                    bank_patched_swapenv() swaps base.SwapEnv for legacy TRAINERS (context manager, restored after).
  3. TolProfile   : residuals under an arbitrary epsilon vector, independent of the warm start (default = TOL).
  4. Connectivity : conn="reject" (skip candidates that disconnect; continue in the pool order; no-op step when none
                    is valid; rejections counted) or conn="legacy" (each method's original behaviour).
  5. CandidateLaw : existing candidates_for pool (32, frac_bridge 0.5); rng="seeded" draws the pool and the K-order
                    from RNGs keyed by SeedSequence(seed, target_id, step, stream); rng="legacy" uses the global RNG
                    exactly as legacy code. Realised bridge count is recorded (instrumented copy of candidates_for,
                    self-checked against the original at import-time use).
  6. ORACLE       : counter of true-metric evaluations (BankEnv.residuals), split by phase.
  7. Scorers      : greedy score in {wl1 (= -phi, W_POT weight 3 on spectral_gap), W (max|res|), l1 (mean|res|)},
                    value net (VAL.value_of), learned D0Policy, random, generic head score_fn, beam (rank score
                    separated from the W<=u success check; first hit over every evaluated node).
  8. rollout()    : per-target trajectory (per-step metrics + residual 5-vectors, chosen swap, oracle calls,
                    rejections, realised bridge count), first-hit step per band, wall and process CPU time.
  9. seed_everything(), code_version(), manifest/IO helpers (tag contract r_mlj_*, per-(seed,method) files).
 10. Oracle (set_oracle; author decision 2026-11-09): every mlj CLI takes --oracle {dense,eigsh}, default dense, and
                    installs it by replacing chdgn.metrics.METRIC_FUNCTIONS entries (compute_metrics looks them up per
                    call), so bank targets, all candidate/trajectory residuals, legacy-trainer labels and satisfaction
                    checks use the same oracle. 'eigsh' = the chdgn eigsh path made STRICT. Under both, eigensolver
                    exceptions / non-finite values raise OracleError (never a 0.0 surrogate): inside rollouts the
                    candidate is invalid (counted in oracle_error), a failed post-step evaluation undoes the swap
                    (no-op step), a failure on G0 or inside a legacy trainer aborts the job. Banks are stored per
                    oracle and refuse the other oracle. 'seeded_eigsh' (fixed start vector) is a self-test device only.

CLI (run from direction5/):
  python mlj/protocol.py build-bank --seed 0 --split eval --n 20 [--oracle dense]
  python mlj/protocol.py build-bank --seed 0 --split train --n 12 [--oracle dense]
  python mlj/protocol.py selftest --seed 9000 --T 10          # G0 injection + legacy reproduction checks
  python mlj/protocol.py --smoke                             # tiny bank (smoke dir) + selftest
"""
from __future__ import annotations

import argparse, contextlib, dataclasses, fcntl, hashlib, json, logging, math, os, platform, random, subprocess, sys, time
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent          # direction5/
REPO = D5.parent
for _p in ("poc", "direction0", "direction4", "direction1", "src"):   # same order as exp_d5_13
    sys.path.insert(0, str(REPO / _p))
sys.path.insert(0, str(D5))

import numpy as np
import networkx as nx
import pandas as pd
import torch

import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d0_common as d0
import d4_tightband as TB
import d5_io
import exp_d5_1_beam as BEAM
import exp_d5_4_value_policy as VAL
import exp_d5_13_unified_benchmark as U
import chdgn.metrics as CM

log = logging.getLogger("mlj")
DEV = d0.DEV
KEYS = list(base.KEYS)
TOL_VEC = np.array([base.TOL[k] for k in KEYS], np.float64)
BANDS = list(U.BANDS)
TRAIN_BAND = U.TRAIN_BAND
get_band = U.get_band
RES = d5_io.RES
MANI = d5_io.MANI
CKPT = d5_io.CKPT
LOGS = RES / "logs"
BANK_DIR = RES / "g0bank_r_mlj"          # basename must contain "_r_" so remote_sync pull fetches it
TAG_PREFIX = "r_mlj_"
SALT = 20261109                            # fixed salt of the seeded candidate law (part of the protocol)
STREAM = {"pool": 1, "order": 2, "beam_pool": 3, "beam_order": 4, "aux": 5}

# audits R2-M04 / R3-M02 — bank RNG design "mixed-v1" (a DOCUMENTED MIXED design; src/chdgn is not modified):
#   * SeedSequence-derived seeds (BANK_ROOT_ENTROPY, spawn_key=(split_code, seed, target_id, purpose_code)) control
#     (a) the target draw (same law as e37.sample_targets, own stream per target) and (b) the global random/NumPy
#     state set by base.SwapEnv._start right before the warm start, which drives Stage 1 (degree sequence / WS / ER).
#   * Stages 2-6 construct UNSEEDED random.Random() / np.random.default_rng(), and Stage 5 calls eigsh without an rng:
#     those streams come from OS entropy (assumed independent across entries under normal OS entropy; not
#     reproducible from the seeds). The power-law Stage-1 path (degree_gamma set) also uses an unseeded default_rng()
#     — not used by the current queue (degree_gamma is None -> WS/ER under the seeded global state).
#   * Consequently banks are reproducible by STORAGE (stored G0 + adjacency order + hashes + RNG states), NOT by
#     regeneration from the seeds. No seed value is shared across entries (check_derived_seeds); what entries share is
#     the sampler law and the warm-start algorithm. The legacy warm-seed rule survives only in the selftest's legacy
#     captures (rng_design="legacy-selftest").
BANK_RNG_DESIGN = "mixed-v1"
BANK_RNG_DESCRIPTION = ("mixed-v1: SeedSequence-derived seeds control the target draw and the global random/NumPy state "
                        "at the warm start (Stage 1); Stages 2-6 (incl. Stage-5 eigsh) draw from OS entropy via unseeded "
                        "RNG constructors. Banks are reproducible by storage (stored G0, hashes), not by regeneration.")
BANK_ROOT_ENTROPY = 0x5EED_2026_1109_0A11CE   # fixed root entropy of design mixed-v1 (do not change; part of the design)
SPLIT_CODE = {"eval": 1, "train": 2, "calib": 3}
PURPOSE_CODE = {"target": 1, "warm": 2}


def derived_seed(split, seed, ti, purpose):
    ss = np.random.SeedSequence(entropy=BANK_ROOT_ENTROPY,
                                spawn_key=(SPLIT_CODE[split], int(seed), int(ti), PURPOSE_CODE[purpose]))
    return int(ss.generate_state(1, dtype=np.uint32)[0])     # uint32: valid for random.seed and np.random.seed


def check_derived_seeds(plan):
    """plan: iterable of (split, seed, n). Asserts that every derived target and warm seed is distinct (incl. across
    purposes). Returns the number of entries checked."""
    vals, n = {}, 0
    for split, seed, k in plan:
        for ti in range(k):
            for pur in PURPOSE_CODE:
                v = derived_seed(split, seed, ti, pur)
                if v in vals:
                    raise RuntimeError(f"derived seed collision {v}: {(split, seed, ti, pur)} vs {vals[v]}")
                vals[v] = (split, seed, ti, pur); n += 1
    return n // len(PURPOSE_CODE)


def sample_target_ss(split, seed, ti, kbar=6, N=200):
    """One target from its own stream (same distribution as e37.sample_targets; installed oracle via target_from)."""
    rng = np.random.default_rng(derived_seed(split, seed, ti, "target"))
    p = float(rng.uniform(0.02, 0.5))
    G = nx.watts_strogatz_graph(N, kbar, p, seed=int(rng.integers(1_000_000_000)))
    if not nx.is_connected(G):
        G = nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())
    return e37.target_from(G), {"ws_p": p}


# warm-start conventions of exp_d5_13 (eval: roller(sp, 7000+seed+ti); BC/DAgger/PPO: seed0=100+seed, _start(seed0+i))
SPLITS = {
    "eval":  dict(target_seed=lambda s: 7000 + s, warm_seed=lambda s, ti: 7000 + s + ti),
    "train": dict(target_seed=lambda s: 1000 + s, warm_seed=lambda s, ti: 100 + s + ti),
    "calib": dict(target_seed=lambda s: 8000 + s, warm_seed=lambda s, ti: 8000 + s + ti),
}


# ───────────────────────────── provenance / environment ─────────────────────────────
from mlj import provenance as _prov            # stdlib-only content hash (audit M01)

_CODE_CACHE = {}


def code_version():
    """Content hash of all pushed source files (mlj/provenance.py), computed in THIS process (recomputable anywhere).
    The git HEAD and the pushed CODE_VERSION.txt first line are recorded separately by code_provenance()."""
    if "h" not in _CODE_CACHE:
        _CODE_CACHE["h"], _CODE_CACHE["n"] = _prov.source_hash(REPO)
    return _CODE_CACHE["h"]


def code_provenance():
    try:
        lines = (D5 / "orchestrator_rtx" / "CODE_VERSION.txt").read_text().splitlines()
    except Exception:
        lines = []
    pushed = lines[0].strip() if lines else ""
    pushed_exec = lines[1].strip() if len(lines) > 1 and lines[1].startswith("exec-") else ""
    code_version()
    side = "remote" if (D5 / "orchestrator_rtx" / "queue.json").exists() else "local"
    ex = _prov.exec_hash(REPO, side)
    return {"CODE_VERSION": _CODE_CACHE["h"], "n_source_files": _CODE_CACHE["n"], "git_head": _prov.git_head(REPO),
            "EXEC_CONFIG": ex, "exec_side": side,
            "pushed_CODE_VERSION_txt": pushed, "matches_pushed": (pushed == _CODE_CACHE["h"]) if pushed else None,
            "pushed_EXEC_CONFIG": pushed_exec, "exec_matches_pushed": (pushed_exec == ex) if pushed_exec else None}


THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS")
if os.environ.get("OMP_NUM_THREADS"):          # audit N02: torch intra-op threads follow the launch limit
    try:
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    except Exception:
        pass


def thread_info():
    info = {k: os.environ.get(k, "") for k in THREAD_ENV}
    info["torch_num_threads"] = torch.get_num_threads()
    try:
        import threadpoolctl
        info["threadpools"] = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                               for d in threadpoolctl.threadpool_info()]
    except Exception as e:
        info["threadpools"] = f"unavailable: {e!r}"
    return info


def env_versions():
    """Environment fingerprint (networkx is pinned: graph_from_record writes G._adj, a networkx-3.x internal)."""
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "networkx": nx.__version__, "torch": torch.__version__, "pandas": pd.__version__, "host": platform.node(),
            "omp_threads": os.environ.get("OMP_NUM_THREADS", ""), "device": str(DEV)}


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def fingerprint(**parts):
    """Run/data fingerprint = sha256 over named parts (config, CODE_VERSION, ORACLE_ID, bank digests ...)."""
    return sha256_json(parts)


def seed_everything(s):
    """Fix python/numpy/torch RNGs. Called before EVERY trainer (DAgger/PPO legacy code never seeded torch)."""
    s = int(s)
    random.seed(s); np.random.seed(s % (2 ** 32)); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def check_tag(tag, smoke=False):
    if not tag.startswith(TAG_PREFIX):
        raise SystemExit(f"tag '{tag}' must start with '{TAG_PREFIX}' (remote-sync naming contract)")
    if smoke and not tag.startswith(TAG_PREFIX + "smoke"):
        raise SystemExit(f"smoke tag must start with '{TAG_PREFIX}smoke'")


def setup_logging(logfile=None):
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        h = logging.StreamHandler(); h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%H:%M:%S"))
        root.addHandler(h)
    if logfile is not None:
        for h in [h for h in root.handlers if getattr(h, "_mlj", False)]:   # one per-job log file at a time
            root.removeHandler(h); h.close()
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile); fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(name)s  %(message)s"))
        fh._mlj = True
        root.addHandler(fh)
    logging.getLogger("chdgn").setLevel(logging.WARNING)


# audit R2-M03: every process run has an ATTEMPT_ID (orchestrator attempt marker + a per-process uuid); every output
# file carries (fingerprint, attempt_id); a completion BUNDLE lists the required files with content hashes.
import uuid as _uuid
ATTEMPT_ID = f"{os.environ.get('R1_JOB_ATTEMPT', 'local')}:{_uuid.uuid4().hex[:12]}"


def stamp(df, fp):
    """Add run fingerprint + attempt id columns to an output table (returns df)."""
    df = df.copy()
    df["fingerprint"] = fp; df["attempt_id"] = ATTEMPT_ID
    return df


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BUNDLE_SCHEMA = 3
_HEX64 = set("0123456789abcdef")


def rel_names(bundle_path, files):
    """Bundle-relative names of files (how they are keyed inside the bundle)."""
    return [os.path.relpath(f, Path(bundle_path).parent) for f in files]


MANIFEST_KINDS = {"mlj_uni", "mlj_c2", "mlj_s02", "mlj_s03"}     # run kinds whose bundle must link their manifest


def required_files(kind, pre, beam=False, ckpt=None, data=None, ckpts=()):
    """THE per-run-kind required-file definition (audit R4-M01), shared by every writer, skip check and aggregate.
    pre: the run's output prefix (Path/str without suffix). Returns Paths (the manifest is required separately)."""
    pre = str(pre)
    if kind == "mlj_uni":
        out = [Path(pre + "_traj.csv"), Path(pre + "_targets.csv"), Path(pre + "_timing.csv"), Path(pre + ".csv")]
        out += [Path(pre + "_beamnodes.csv")] if beam else []
        out += [Path(ckpt)] if ckpt is not None else []
        return out
    if kind == "mlj_c2":
        return ([Path(data)] + [Path(f"{pre}_{x}.csv") for x in ("labels", "state", "heads", "traj", "rollout_targets",
                                                                 "rollout")] + [Path(pre + "_summary.md")]
                + [Path(c) for c in ckpts])
    if kind == "mlj_s02":
        return ([Path(pre + "_graphs.pkl.gz")] + [Path(f"{pre}_{x}.csv") for x in ("graphs", "calls", "choice", "summary")]
                + [Path(pre + "_summary.md")])
    if kind == "mlj_s03":
        return [Path(pre + "_cert.csv"), Path(pre + "_summary.csv"), Path(pre + "_summary.md")]
    if kind == "mlj_s05":
        return [Path(pre + "_timing_table.csv"), Path(pre + "_timing_missing.csv"), Path(pre + "_timing_table.md")]
    raise ValueError(kind)


def write_bundle(path, fp, files, extra=None, kind="", manifest=None):
    """Completion manifest, written LAST (it is the done marker): run kind, schema, fingerprint, attempt id, code /
    oracle ids, the sha256 of every required file, and (for MANIFEST_KINDS) an explicit 'manifest' path field."""
    if not kind:
        raise ValueError("write_bundle: run kind required")
    path = Path(path)
    if kind in MANIFEST_KINDS:
        if manifest is None:
            raise ValueError(f"write_bundle: kind {kind} requires its manifest")
        files = list(files) + ([manifest] if Path(manifest) not in [Path(f) for f in files] else [])
    m = {"schema": BUNDLE_SCHEMA, "kind": kind, "fingerprint": fp, "attempt_id": ATTEMPT_ID,
         "manifest": os.path.relpath(manifest, path.parent) if manifest is not None else None,
         "CODE_VERSION": code_version(), "ORACLE_ID": oracle_id(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
         "files": {os.path.relpath(f, path.parent): file_sha256(f) for f in files}, **(extra or {})}
    atomic_write_text(path, json.dumps(m, indent=1))
    return m


def bundle_status(path, fp=None, kind=None, required=None):
    """('missing' | 'complete' | 'fingerprint_mismatch' | 'incomplete:<reason>', bundle-or-None).
    'complete' requires (R3-M03): a dict of the current schema and the expected run kind; a NON-EMPTY 'files' map of
    str -> sha256-hex; every caller-REQUIRED file listed; every listed file present with the recorded hash; and the
    fingerprint (when given)."""
    path = Path(path)
    if not path.exists():
        return "missing", None
    try:
        b = json.loads(path.read_text())
    except Exception as e:
        return f"incomplete:unreadable bundle ({e!r})", None
    if not isinstance(b, dict) or b.get("schema") != BUNDLE_SCHEMA:
        return "incomplete:bundle schema", b if isinstance(b, dict) else None
    if kind is not None and b.get("kind") != kind:
        return f"incomplete:bundle kind {b.get('kind')} != {kind}", b
    if fp is not None and b.get("fingerprint") != fp:
        return "fingerprint_mismatch", b
    files = b.get("files")
    if not isinstance(files, dict) or not files:
        return "incomplete:empty or missing file map", b
    for name, h in files.items():
        if not (isinstance(name, str) and name and isinstance(h, str) and len(h) == 64 and set(h) <= _HEX64):
            return f"incomplete:bad file entry {name!r}", b
    miss = [r for r in (required or []) if r not in files]
    if miss:
        return f"incomplete:required file(s) not listed {miss}", b
    if b.get("kind") in MANIFEST_KINDS:        # R4-M01: the manifest is linked by an explicit path and required
        mf = b.get("manifest")
        if not (isinstance(mf, str) and mf and mf in files):
            return "incomplete:manifest not linked", b
    for name, h in files.items():
        f = path.parent / name
        if not f.exists():
            return f"incomplete:missing {name}", b
        if file_sha256(f) != h:
            return f"incomplete:hash changed {name}", b
    return "complete", b


def completion_gate(bundle_path, fp, force=False, what="", kind=None, required=None, extra_ok=None):
    """Common skip rule (completion = a COMPLETE bundle everywhere): complete bundle with the same fingerprint (and
    extra_ok(bundle) is True, e.g. same selected model) -> skip; same name with another fingerprint -> refuse unless
    force; missing / incomplete / extra check failed -> run (logged with the reason)."""
    st, b = bundle_status(bundle_path, fp, kind, required)
    if force:
        return False
    if st == "complete":
        why = extra_ok(b) if extra_ok else True
        if why is True:
            print(f"[skip] {Path(bundle_path).name}: complete bundle with the same fingerprint ({what})"); return True
        log.warning(f"[bundle] {Path(bundle_path).name}: complete but {why} -> re-evaluating"); return False
    if st == "fingerprint_mismatch":
        raise SystemExit(f"{Path(bundle_path).name} exists with fingerprint {b.get('fingerprint')} != {fp}: "
                         f"use a new --tag or an explicit regeneration flag")
    if st != "missing":
        log.warning(f"[bundle] {Path(bundle_path).name}: {st} -> result regeneration")
    return False


def write_manifest(exp, tag, seed, label, params, fp):
    """Per-(exp, tag, seed, label) manifest; never overwrites (timestamp suffix if the name exists). fp is required."""
    if not fp:
        raise ValueError("write_manifest: run fingerprint required")
    MANI.mkdir(exist_ok=True)
    p = MANI / f"{exp}_{tag}_seed{seed}_{label}.json"
    if p.exists():
        p = MANI / f"{exp}_{tag}_seed{seed}_{label}__{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.json"
    m = {"exp": exp, "tag": tag, "seed": seed, "label": label, "CODE_VERSION": code_version(),
         "provenance": code_provenance(), "ORACLE_ID": oracle_id(), "fingerprint": fp, "attempt_id": ATTEMPT_ID,
         "time": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env_versions(), "threads": thread_info(),
         "params": {k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v))
                    for k, v in params.items()}}
    p.write_text(json.dumps(m, indent=2, default=str))
    return p


def atomic_write_text(path, text):
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text); os.replace(tmp, path)


def atomic_to_csv(df, path):
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False); os.replace(tmp, path)


def atomic_torch_save(obj, path):
    """Save to a temp file, re-load it (integrity check), then os.replace (audit M03)."""
    import pickle as _pk
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    torch.load(tmp, map_location="cpu", weights_only=False)
    os.replace(tmp, path)


def atomic_pickle_gz(obj, path):
    import gzip, pickle as _pk
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb") as f:
        _pk.dump(obj, f)
    with gzip.open(tmp, "rb") as f:
        _pk.load(f)
    os.replace(tmp, path)


def load_or_quarantine(path, loader):
    """Load a cache/checkpoint; a corrupt file is renamed *.corrupt.<time> and None is returned (caller regenerates)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return loader(path)
    except Exception as e:
        bad = path.with_name(f"{path.name}.corrupt.{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(path, bad)
        log.error(f"[cache] {path.name} unreadable ({e!r}) -> moved to {bad.name}; regenerating")
        return None


def gz_pickle_load(path):
    import gzip, pickle as _pk
    with gzip.open(path, "rb") as f:
        return _pk.load(f)


def torch_load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Timer:
    """wall (time.time) + process CPU (time.process_time) + oracle calls for a phase."""
    def __init__(self):
        self.w0 = time.time(); self.c0 = time.process_time(); self.o0 = ORACLE.total

    def read(self):
        return dict(wall_s=round(time.time() - self.w0, 3), cpu_s=round(time.process_time() - self.c0, 3),
                    oracle_calls=ORACLE.total - self.o0)


# ───────────────────────────── oracle counter / modes ─────────────────────────────
class OracleCounter:
    def __init__(self):
        self.total = 0; self.errors = 0; self.by_phase = {}; self._phase = "other"

    @contextlib.contextmanager
    def phase(self, name):
        prev = self._phase; self._phase = name
        try:
            yield
        finally:
            self._phase = prev

    def hit(self):
        self.total += 1; self.by_phase[self._phase] = self.by_phase.get(self._phase, 0) + 1


ORACLE = OracleCounter()
_ORIG_EIGSH = CM.eigsh
_ORIG_FUNCS = {k: CM.METRIC_FUNCTIONS[k] for k in ("spectral_gap", "modularity", "assortativity")}
_ORIG_SG = _ORIG_FUNCS["spectral_gap"]
ORACLE_MODE = "legacy"           # import-time state = untouched chdgn; every mlj entry point calls set_oracle(...)
ORACLE_CHOICES = ["dense", "eigsh"]   # public CLI choices; default dense (author decision 2026-11-09)


class OracleError(RuntimeError):
    """A true-metric evaluation failed (eigensolver exception or non-finite value). Never mapped to 0.0 in mlj."""


def spectral_gap_dense(G):
    """Same matrix / guards / definition as chdgn.metrics.spectral_gap (normalized Laplacian in G's node order,
    second-smallest eigenvalue, max(0,.), 0.0 for n<=2 or no edges) but dense LAPACK eigvalsh. Exceptions RAISE."""
    n = G.number_of_nodes()
    if n <= 2 or G.number_of_edges() == 0:
        return 0.0
    try:
        L = nx.normalized_laplacian_matrix(G).toarray().astype(float)
        vals = np.linalg.eigvalsh(L)
    except Exception as e:
        raise OracleError(f"dense eigvalsh failed: {e!r}") from e
    v = float(vals[1])
    if not np.isfinite(v):
        raise OracleError("dense eigvalsh returned non-finite lambda_2")
    return float(max(0.0, v))


def spectral_gap_eigsh_strict(G, rng=None):
    """chdgn.metrics.spectral_gap verbatim (eigsh k=min(3,n-1), which='SM', tol=1e-4, max(0, vals[1])) except that an
    eigsh exception or a non-finite value RAISES OracleError instead of silently returning 0.0."""
    n = G.number_of_nodes()
    if n <= 2 or G.number_of_edges() == 0:
        return 0.0
    try:
        L = nx.normalized_laplacian_matrix(G).astype(float)
        kw = {} if rng is None else {"rng": rng}
        vals = _ORIG_EIGSH(L, k=min(3, n - 1), which="SM", return_eigenvectors=False, tol=1e-4, **kw)
    except Exception as e:
        raise OracleError(f"eigsh failed: {e!r}") from e
    vals = sorted(np.real(vals))
    if not np.isfinite(vals[1]):
        raise OracleError("eigsh returned non-finite lambda_2")
    return float(max(0.0, vals[1]))


def modularity_strict(G):
    """chdgn.metrics.modularity without the except->0.0 (same CNM partition + nx modularity)."""
    if G.number_of_edges() == 0:
        return 0.0
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        return nx.algorithms.community.quality.modularity(G, list(greedy_modularity_communities(G)))
    except Exception as e:
        raise OracleError(f"modularity failed: {e!r}") from e


def assortativity_strict(G):
    """chdgn.metrics.assortativity without the except->0.0."""
    if G.number_of_edges() == 0:
        return 0.0
    try:
        return nx.degree_assortativity_coefficient(G)
    except Exception as e:
        raise OracleError(f"assortativity failed: {e!r}") from e


def set_oracle(mode):
    """Install the true-metric oracle for EVERY evaluation path in this process by replacing entries of
    chdgn.metrics.METRIC_FUNCTIONS (compute_metrics looks them up at call time; base.SwapEnv.residuals,
    e37.target_from, BankEnv.residuals and all legacy trainers go through compute_metrics). The chdgn warm-start
    stages call eigsh directly and are NOT affected (they are construction heuristics; their output is banked).
      dense        : spectral_gap via numpy eigvalsh (deterministic)            [default of all mlj CLIs]
      eigsh        : chdgn eigsh path, strict (exceptions raise; rng=None -> fresh OS entropy per call)
      seeded_eigsh : strict eigsh with a fixed start-vector rng (self-test device only)
      legacy       : untouched chdgn functions (exceptions -> 0.0); oracle_stability reference / import state only
    Modularity and assortativity are made strict (no except->0.0) in every mode except legacy."""
    global ORACLE_MODE
    CM.eigsh = _ORIG_EIGSH
    for k, f in _ORIG_FUNCS.items():
        CM.METRIC_FUNCTIONS[k] = f
    if mode == "legacy":
        ORACLE_MODE = mode; return
    if mode == "dense":
        sg = spectral_gap_dense
    elif mode == "eigsh":
        sg = spectral_gap_eigsh_strict
    elif mode == "seeded_eigsh":
        def sg(G):
            return spectral_gap_eigsh_strict(G, rng=np.random.default_rng(0))
    else:
        raise ValueError(mode)
    CM.METRIC_FUNCTIONS["spectral_gap"] = sg
    CM.METRIC_FUNCTIONS["modularity"] = modularity_strict
    CM.METRIC_FUNCTIONS["assortativity"] = assortativity_strict
    ORACLE_MODE = mode


def compute5(G):
    """The 5 KEYS metrics under the installed oracle; raises OracleError on failure or any non-finite value."""
    try:
        m = CM.compute_metrics(G, KEYS)
    except OracleError:
        raise
    except Exception as e:
        raise OracleError(f"compute_metrics failed: {e!r}") from e
    bad = [k for k in KEYS if not np.isfinite(m[k])]
    if bad:
        raise OracleError(f"non-finite metric(s) {bad}")
    return m


ORACLE_POLICY = "strict-v1: exception/non-finite -> OracleError; eval: candidate invalid / post-step undo+noop / G0 fatal; " \
                "train/collect: abort job after dumping the failing graph"


def oracle_id(mode=None):
    """ORACLE_ID = mode + sha256(source of every function on the true-metric path, TOL, error policy). Changing the
    definition (code), the tolerances or the error policy changes the id; banks/caches with another id are refused."""
    import inspect
    mode = mode or ORACLE_MODE
    fns = {"legacy": [_ORIG_SG, _ORIG_FUNCS["modularity"], _ORIG_FUNCS["assortativity"]],
           "dense": [spectral_gap_dense, modularity_strict, assortativity_strict],
           "eigsh": [spectral_gap_eigsh_strict, modularity_strict, assortativity_strict],
           "seeded_eigsh": [spectral_gap_eigsh_strict, modularity_strict, assortativity_strict]}[mode]
    fns = fns + [CM.compute_metrics, CM.clustering_coefficient, CM.avg_path_length, compute5]
    src = [inspect.getsource(f) for f in fns]
    return f"{mode}:" + sha256_json({"mode": mode, "src": src, "tol": {k: float(base.TOL[k]) for k in KEYS},
                                     "keys": KEYS, "policy": ORACLE_POLICY})[:20]


TRAIN_PHASES = ("train", "collect")


def dump_oracle_failure(G, targets, err, where=""):
    """Training/collection oracle failures abort the job (conservative policy, audit M08) — but first preserve the
    failing graph, its target, phase and exception (results/mlj_oraclefail_r_mlj_<pid>_<time>.json)."""
    try:
        p = RES / f"mlj_oraclefail_r_mlj_{os.getpid()}_{time.strftime('%Y%m%d-%H%M%S')}_{ORACLE.total}.json"
        atomic_write_text(p, json.dumps({"phase": ORACLE._phase, "where": where, "oracle": ORACLE_MODE,
                                         "ORACLE_ID": oracle_id(), "exception": repr(err), "edge_sha1": edge_sha1(G),
                                         "targets": {k: float(v) for k, v in dict(targets).items()},
                                         "graph": graph_to_record(G), "CODE_VERSION": code_version()}))
        log.error(f"[oracle] {ORACLE._phase}-phase failure ({err}) graph {edge_sha1(G)[:12]} saved to {p.name}; aborting")
    except Exception as e2:
        log.error(f"[oracle] failure dump failed: {e2!r}")


def counted_residuals(env, G):
    """Strict + counted TOL-unit residuals for any SwapEnv-like env (used by BankEnv and InstrumentedSwapEnv)."""
    ORACLE.hit()
    try:
        m = compute5(G)
        r = np.array([(m[k] - env.targets[k]) / base.TOL[k] for k in KEYS], np.float32)
        if not np.all(np.isfinite(r)):
            raise OracleError("non-finite residual")
    except OracleError as e:
        env.oracle_errors = getattr(env, "oracle_errors", 0) + 1; ORACLE.errors += 1
        if ORACLE._phase in TRAIN_PHASES:
            dump_oracle_failure(G, env.targets, e, type(env).__name__)
        raise
    env.last_m = m
    _log_call(G, r)
    return r


# optional oracle-call log (self-test only): list of (edge_sha1, residual tuple)
CALL_LOG = None


def _log_call(G, r):
    if CALL_LOG is not None:
        CALL_LOG.append((edge_sha1(G), tuple(float(x) for x in r)))


# ───────────────────────────── graph serialisation ─────────────────────────────
def graph_to_record(G):
    """Node order + adjacency insertion order (exact networkx dict order)."""
    return {"nodes": [int(u) for u in G.nodes()],
            "adj": [[int(u), [int(v) for v in G.adj[u]]] for u in G.nodes()]}


def graph_from_record(rec):
    """Rebuild a Graph with IDENTICAL node and per-node neighbour order (writes G._adj directly; nx 3.x layout)."""
    G = nx.Graph(); G.add_nodes_from(rec["nodes"])
    shared = {}
    for u, nbrs in rec["adj"]:
        au = G._adj[u]
        for v in nbrs:
            key = (u, v) if u < v else (v, u)
            au[v] = shared.setdefault(key, {})
    return G


def edge_sha1(G):
    es = sorted((int(u), int(v)) if u < v else (int(v), int(u)) for u, v in G.edges())
    h = hashlib.sha1(f"n={G.number_of_nodes()};".encode()); h.update(json.dumps(es).encode())
    return h.hexdigest()


def order_sha1(rec):
    return hashlib.sha1(json.dumps([rec["nodes"], rec["adj"]]).encode()).hexdigest()


def py_state_to_json(st):
    return [st[0], list(st[1]), st[2]]


def py_state_from_json(js):
    return (js[0], tuple(js[1]), js[2])


def np_state_to_json(st):
    return [st[0], [int(x) for x in st[1]], int(st[2]), int(st[3]), float(st[4])]


def np_state_from_json(js):
    return (js[0], np.array(js[1], dtype=np.uint32), js[2], js[3], js[4])


def tkey(t):
    return tuple(float(t[k]) for k in KEYS)


# ───────────────────────────── G0 bank ─────────────────────────────
class _RecordingEnv(base.SwapEnv):
    """Legacy SwapEnv that RECORDS what its first _start(seed) produced (raw G + RNG states). Behaviour unchanged."""
    def __init__(self, spec, forward_sweep=True):
        super().__init__(spec, forward_sweep); self.captured = {}

    def _start(self, seed):
        hit = seed in self._cache
        G = super()._start(seed)
        if not hit:
            self.captured[seed] = {"graph": graph_to_record(G), "py_rng": py_state_to_json(random.getstate()),
                                   "np_rng": np_state_to_json(np.random.get_state())}
            _RecordingEnv.instances.append((self, seed))
        return G

    def residuals(self, G):
        r = super().residuals(G); _log_call(G, r); return r


_RecordingEnv.instances = []


def bank_file(seed, split, bank_dir=None, oracle=None):
    """One file per (seed, split, oracle): a bank built under one oracle is never picked up under the other."""
    return Path(bank_dir or BANK_DIR) / f"g0bank_r_mlj_seed{seed}_{split}_{oracle or ORACLE_MODE}.json"


def _require_bank_oracle():
    if ORACLE_MODE not in ORACLE_CHOICES:
        raise RuntimeError(f"G0 bank needs oracle in {ORACLE_CHOICES} (installed: {ORACLE_MODE}); call set_oracle first")


DIGEST_FIELDS = ("seed", "split", "target_id", "warm_seed", "target", "tol", "graph", "py_rng", "np_rng", "oracle",
                 "oracle_id", "networkx", "rng_design", "target_seed_derived")


def entry_digest(e):
    """Content digest of everything that defines a bank entry's semantics (targets, G0 + adjacency order, RNG state,
    TOL, oracle id, networkx version)."""
    return sha256_json({k: e[k] for k in DIGEST_FIELDS})


def _finite_dict(d):
    return all(np.isfinite(float(v)) for v in d.values())


def make_entry(seed, split, ti, target, warm_seed, graph_rec, py_rng, np_rng, build_wall=None, build_cpu=None,
               target_cost=None, rng_design="legacy-selftest", target_seed_derived=None):
    if not _finite_dict({k: target[k] for k in KEYS}):
        raise OracleError(f"non-finite target value(s) for seed{seed} {split} t{ti}: {target}")
    G = graph_from_record(graph_rec)
    with ORACLE.phase("bank"):
        ORACLE.hit(); m = compute5(G)
    res0 = [float(np.float32((m[k] - target[k]) / base.TOL[k])) for k in KEYS]
    e = {"seed": int(seed), "split": split, "target_id": int(ti), "warm_seed": int(warm_seed),
         "target": {k: float(target[k]) for k in KEYS}, "target_vec": [float(target[k]) for k in KEYS],
         "tol": {k: float(base.TOL[k]) for k in KEYS},
         "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
         "g0_sha1": edge_sha1(G), "g0_order_sha1": order_sha1(graph_rec),
         "degree_seq": [int(G.degree(u)) for u in graph_rec["nodes"]],
         "connected": bool(nx.is_connected(G)),
         "m0_at_build": {k: float(m[k]) for k in KEYS}, "res0_at_build": res0,
         "graph": graph_rec, "py_rng": py_rng, "np_rng": np_rng,
         # audit B03: the ONE-TIME build cost of this entry (warm start + G0 metrics; target sampling share separately)
         "build_wall_s": build_wall, "build_cpu_s": build_cpu, "build_oracle_calls": 1,
         "target_cost": target_cost or {},
         "CODE_VERSION": code_version(), "oracle": ORACLE_MODE, "oracle_id": oracle_id(), "networkx": nx.__version__,
         "rng_design": rng_design, "target_seed_derived": target_seed_derived}
    e["entry_digest"] = entry_digest(e)
    return e


def validate_entry(e, where="", bank_file_entry=False):
    """Single validation used on bank build fast path, load, direct BankEnv construction (audit M09). Entries read
    from / written to bank files must use the independent-stream design (R2-M04) with the derived seeds."""
    tag = f"bank entry seed{e.get('seed')} {e.get('split')} t{e.get('target_id')} ({where})"
    if bank_file_entry or e.get("rng_design") == BANK_RNG_DESIGN:
        if e.get("rng_design") != BANK_RNG_DESIGN:
            raise RuntimeError(f"{tag}: rng_design {e.get('rng_design')} != {BANK_RNG_DESIGN} (old bank? rebuild it)")
        if e.get("warm_seed") != derived_seed(e["split"], e["seed"], e["target_id"], "warm") or \
                e.get("target_seed_derived") != derived_seed(e["split"], e["seed"], e["target_id"], "target"):
            raise RuntimeError(f"{tag}: stored derived seeds do not match design {BANK_RNG_DESIGN}")
    miss = [k for k in DIGEST_FIELDS + ("entry_digest", "g0_sha1", "g0_order_sha1", "degree_seq", "n_nodes", "n_edges")
            if k not in e]
    if miss:
        raise RuntimeError(f"{tag}: missing fields {miss} (old bank format? rebuild it)")
    if e["oracle"] != ORACLE_MODE or e["oracle_id"] != oracle_id():
        raise RuntimeError(f"{tag}: built with oracle {e['oracle']} / {e['oracle_id']}, installed {ORACLE_MODE} / "
                           f"{oracle_id()} — refusing silent reuse")
    if e["networkx"] != nx.__version__:
        raise RuntimeError(f"{tag}: built under networkx {e['networkx']}, running {nx.__version__} (pinned: G._adj layout)")
    if not (_finite_dict(e["target"]) and _finite_dict(e["tol"])):
        raise RuntimeError(f"{tag}: non-finite target/TOL")
    if any(abs(e["tol"][k] - float(base.TOL[k])) != 0 for k in KEYS):
        raise RuntimeError(f"{tag}: stored TOL {e['tol']} != current TOL {base.TOL}")
    if entry_digest(e) != e["entry_digest"]:
        raise RuntimeError(f"{tag}: entry digest mismatch (content changed)")
    rec = e["graph"]; G = graph_from_record(rec)
    if graph_to_record(G) != rec:
        raise RuntimeError(f"{tag}: serialize/deserialize round trip changed the graph record")
    nodes = set(rec["nodes"])
    for u, nb in rec["adj"]:
        if u in nb or len(set(nb)) != len(nb) or any(v not in nodes or u not in G._adj[v] for v in nb):
            raise RuntimeError(f"{tag}: adjacency inconsistent at node {u}")
    if (G.number_of_nodes(), G.number_of_edges()) != (e["n_nodes"], e["n_edges"]) or \
            [G.degree(u) for u in rec["nodes"]] != e["degree_seq"]:
        raise RuntimeError(f"{tag}: node/edge/degree counts inconsistent")
    if edge_sha1(G) != e["g0_sha1"] or order_sha1(rec) != e["g0_order_sha1"] or edge_sha1(G.copy()) != e["g0_sha1"]:
        raise RuntimeError(f"{tag}: G0 hash check failed")
    return True


def build_entry(seed, split, ti):
    """Bank entry (design mixed-v1): own target draw + own warm seed; the UNMODIFIED legacy warm start
    (base.SwapEnv._start, original TOL via make_spec) is run and captured. build_wall_s/cpu_s cover the warm start AND
    the G0 metric evaluation (R2-N02); the target draw cost is recorded separately in target_cost."""
    t0, c0 = time.time(), time.process_time()
    target, tinfo = sample_target_ss(split, seed, ti)
    tc = {"sample_wall_s": round(time.time() - t0, 4), "sample_cpu_s": round(time.process_time() - c0, 4),
          "sample_oracle_calls": 1, **tinfo}
    warm = derived_seed(split, seed, ti, "warm")
    env = _RecordingEnv(base.make_spec(target), forward_sweep=True)
    t0, c0 = time.time(), time.process_time()
    env._start(warm)
    cap = env.captured[warm]
    e = make_entry(seed, split, ti, target, warm, cap["graph"], cap["py_rng"], cap["np_rng"], None, None, tc,
                   rng_design=BANK_RNG_DESIGN, target_seed_derived=derived_seed(split, seed, ti, "target"))
    e["build_wall_s"] = round(time.time() - t0, 3); e["build_cpu_s"] = round(time.process_time() - c0, 3)
    return e


def _read_bank(p):
    if not p.exists():
        return {"meta": {}, "entries": []}
    return json.loads(p.read_text())


def build_bank(seed, split, n, bank_dir=None):
    """Build (or extend) the bank file for (seed, split) to n targets. File-locked; resumable; never rebuilds an entry
    (each target has its own stream, so extending never re-samples existing targets). Each build session (incl.
    retries after a crash) is logged in meta.build_sessions. Every returned entry passes validate_entry."""
    _require_bank_oracle()
    p = bank_file(seed, split, bank_dir); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        bank = _read_bank(p)
        _check_bank_oracle(bank, p)
        have = {e["target_id"]: e for e in bank["entries"]}
        missing = [ti for ti in range(n) if ti not in have]
        if missing:
            t0, c0, built = time.time(), time.process_time(), 0
            sessions = bank.get("meta", {}).get("build_sessions", [])
            for ti in missing:
                e = build_entry(seed, split, ti)
                validate_entry(e, "build_entry", bank_file_entry=True)
                have[ti] = e; built += 1
                bank["entries"] = [have[i] for i in sorted(have)]
                bank["meta"] = {"seed": seed, "split": split, "oracle": ORACLE_MODE, "oracle_id": oracle_id(),
                                "rng_design": BANK_RNG_DESIGN, "rng_design_description": BANK_RNG_DESCRIPTION,
                                "root_entropy": hex(BANK_ROOT_ENTROPY),
                                "sampler": "sample_target_ss (e37 law, own stream)", "tol": base.TOL,
                                "CODE_VERSION": code_version(), "env": env_versions(),
                                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "build_sessions": sessions + [{"attempt_id": ATTEMPT_ID, "entries_built": built,
                                                               "wall_s": round(time.time() - t0, 3),
                                                               "cpu_s": round(time.process_time() - c0, 3),
                                                               "time": time.strftime("%Y-%m-%d %H:%M:%S")}]}
                atomic_write_text(p, json.dumps(bank))
                log.info(f"[bank] seed{seed} {split} t{ti}: warm={e['warm_seed']} sha1={e['g0_sha1'][:10]} "
                         f"conn={e['connected']} ({e['build_wall_s']}s)")
        out = [have[i] for i in range(n)]
        for e in out:
            validate_entry(e, "build_bank", bank_file_entry=True)
        return out


def _check_bank_oracle(bank, p):
    bo = bank.get("meta", {}).get("oracle"); bid = bank.get("meta", {}).get("oracle_id")
    eo = {e.get("oracle") for e in bank.get("entries", [])}
    if bank.get("entries") and (bo != ORACLE_MODE or eo != {ORACLE_MODE} or bid != oracle_id()):
        raise RuntimeError(f"bank {p.name} was built with oracle {bo}/{eo} id {bid}; refusing to use it with "
                           f"{ORACLE_MODE} id {oracle_id()}")


def load_bank(seed, split, n, bank_dir=None, build_if_missing=True):
    _require_bank_oracle()
    p = bank_file(seed, split, bank_dir)
    bank = _read_bank(p)
    _check_bank_oracle(bank, p)
    have = {e["target_id"]: e for e in bank["entries"]}
    if not all(i in have for i in range(n)):
        if not build_if_missing:
            raise FileNotFoundError(f"bank {p} lacks targets 0..{n-1}")
        log.warning(f"[bank] {p.name}: missing entries -> building (prefer a dedicated build-bank job)")
        return build_bank(seed, split, n, bank_dir)
    out = [have[i] for i in range(n)]
    for e in out:
        validate_entry(e, "load_bank", bank_file_entry=True)
    return out


def bank_digests(entries):
    return [e["entry_digest"] for e in entries]


# ───────────────────────────── env with injected G0 ─────────────────────────────
class BankEnv(base.SwapEnv):
    """SwapEnv whose warm start is the stored G0 (validated on construction; hash re-checked on every _start incl. cache
    hits). rng_on_start='restore': on the first _start(seed) for the stored warm seed, restore the stored post-warm-start
    RNG states (legacy side effect of _start); for any other seed, reseed random/np.random with it (the legacy reseed,
    without the warm-start draws). 'none': leave RNGs untouched."""
    def __init__(self, entry, forward_sweep=True, rng_on_start="restore"):
        validate_entry(entry, "BankEnv")
        super().__init__(base.make_spec(entry["target"]), forward_sweep)
        self.entry = entry; self.rng_on_start = rng_on_start; self.last_m = None; self.start_seeds = []

    def _start(self, seed):
        if seed in self._cache:
            G = self._cache[seed].copy()
            if edge_sha1(G) != self.entry["g0_sha1"]:
                raise RuntimeError("BankEnv: cached G0 hash mismatch")
            return G
        G = graph_from_record(self.entry["graph"])
        if edge_sha1(G) != self.entry["g0_sha1"]:
            raise RuntimeError("BankEnv: stored G0 hash mismatch")
        if self.rng_on_start == "restore":
            if seed == self.entry["warm_seed"]:
                random.setstate(py_state_from_json(self.entry["py_rng"]))
                np.random.set_state(np_state_from_json(self.entry["np_rng"]))
            else:
                random.seed(seed); np.random.seed(seed)
        self.start_seeds.append(seed)
        self._cache[seed] = G.copy()
        return G

    oracle_errors = 0

    def residuals(self, G):
        """TOL-unit residuals (legacy semantics). Raises OracleError (counted) — never returns a 0.0 surrogate."""
        return counted_residuals(self, G)


class InstrumentedSwapEnv(base.SwapEnv):
    """LEGACY warm start (real _start) but strict + counted oracle (audit M08: G0 choice decoupled from instrumentation)."""
    oracle_errors = 0
    last_m = None

    def residuals(self, G):
        return counted_residuals(self, G)


@contextlib.contextmanager
def instrumented_swapenv():
    orig = base.SwapEnv; base.SwapEnv = InstrumentedSwapEnv
    try:
        yield
    finally:
        base.SwapEnv = orig


@contextlib.contextmanager
def bank_patched_swapenv(entries, strict=True):
    """Within the block, base.SwapEnv(spec) returns a BankEnv for the bank entry whose target equals spec's targets.
    Used to start LEGACY trainers (BC/DAgger/PPO/SCST/value collect) from the banked train G0s."""
    lookup = {tkey(e["target"]): e for e in entries}
    orig = base.SwapEnv

    class _Patched(BankEnv):
        def __init__(self, spec, forward_sweep=True):
            e = lookup.get(tkey(spec.scalar_targets))
            if e is None:
                if strict:
                    raise KeyError("bank_patched_swapenv: target not in bank")
                orig.__init__(self, spec, forward_sweep); self.entry = None; return
            BankEnv.__init__(self, e, forward_sweep=forward_sweep)

    base.SwapEnv = _Patched
    try:
        yield
    finally:
        base.SwapEnv = orig


# ───────────────────────────── tolerance profile ─────────────────────────────
@dataclasses.dataclass
class TolProfile:
    name: str = "tol"
    eps: tuple = tuple(float(base.TOL[k]) for k in KEYS)

    @property
    def is_default(self):
        return all(abs(a - b) == 0 for a, b in zip(self.eps, TOL_VEC))

    def res(self, m, targets):
        return np.array([(m[k] - targets[k]) / self.eps[i] for i, k in enumerate(KEYS)], np.float32)

    @staticmethod
    def parse(name, eps_csv):
        if not eps_csv:
            return TolProfile()
        v = tuple(float(x) for x in eps_csv.split(","))
        if len(v) != 5 or not all(np.isfinite(x) and x > 0 for x in v):
            raise ValueError(f"eps needs 5 finite positive values in KEYS order, got {v}")
        return TolProfile(name=name or "custom", eps=v)

    @property
    def short_id(self):
        return "tol" if self.is_default else f"{self.name}{sha256_json(list(self.eps))[:8]}"


# ───────────────────────────── candidate law ─────────────────────────────
def _ss_int(*ints):
    return int(np.random.SeedSequence([int(x) for x in ints] + [SALT]).generate_state(1)[0])


def _spectral_instr(G, k, fiedler, frac_bridge):
    """Instrumented copy of base.sample_candidates_spectral: identical RNG calls, also returns #bridge-built."""
    if frac_bridge <= 0 or fiedler is None or fiedler.size == 0:
        return base.sample_candidates(G, k), 0
    pos = fiedler >= 0
    edges = list(G.edges())
    pos_edges = [(u, v) for u, v in edges if pos[u] and pos[v]]
    neg_edges = [(u, v) for u, v in edges if (not pos[u]) and (not pos[v])]
    cands, seen = [], set()
    n_bridge = int(k * frac_bridge); tries = 0
    while len(cands) < n_bridge and pos_edges and neg_edges and tries < k * 10:
        tries += 1
        a, b = random.choice(pos_edges); c, d = random.choice(neg_edges)
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        key = (a, b, c, d)
        if key in seen:
            continue
        seen.add(key); cands.append(key)
    nb = len(cands)
    cands += base.sample_candidates(G, k - len(cands))
    return cands[:k], min(nb, k)


def candidates_instrumented(G, n, abl):
    """Instrumented copy of base.candidates_for -> (cands, pe_feat, n_bridge_built)."""
    pe = base.laplacian_pe(G, n, max(abl.k_pe, 1))
    fied = pe[:, 0] if pe.shape[1] > 0 else None
    cands, nb = _spectral_instr(G, base.K_CANDIDATES, fied, abl.frac_bridge)
    pe_feat = pe[:, :abl.k_pe] if abl.k_pe > 0 else None
    return cands, pe_feat, nb


def check_candidates_instrumented(G, abl, trials=3, seed=12345):
    """Assert the instrumented copy equals base.candidates_for (same output, same final RNG state)."""
    n = G.number_of_nodes(); st = random.getstate()
    try:
        for t in range(trials):
            random.seed(seed + t); c1, p1 = base.candidates_for(G, n, abl); s1 = random.getstate()
            random.seed(seed + t); c2, p2, _ = candidates_instrumented(G, n, abl); s2 = random.getstate()
            assert c1 == c2 and s1 == s2 and ((p1 is None and p2 is None) or np.array_equal(p1, p2)), \
                "candidates_instrumented diverged from base.candidates_for"
    finally:
        random.setstate(st)
    return True


class CandidateLaw:
    """rng='legacy': global random (exact legacy consumption). rng='seeded': pool drawn with the global random module
    re-seeded from SeedSequence(seed, target_id, step, stream, sub) and then RESTORED; K-order = permutation from a
    numpy Generator keyed the same way. Common random numbers across methods; not 'identical candidates' once states differ."""
    def __init__(self, rng_mode, seed, target_id, abl):
        self.mode = rng_mode; self.seed = int(seed); self.tid = int(target_id); self.abl = abl

    def pool(self, G, n, step, sub=0, stream="pool"):
        if self.mode == "legacy":
            return candidates_instrumented(G, n, self.abl)
        st = random.getstate()
        try:
            random.seed(_ss_int(self.seed, self.tid, step, STREAM[stream], sub))
            return candidates_instrumented(G, n, self.abl)
        finally:
            random.setstate(st)

    def order(self, m, step, sub=0, stream="order"):
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            [self.seed, self.tid, int(step), STREAM[stream], int(sub), SALT])))
        return [int(i) for i in g.permutation(m)]


# ───────────────────────────── scoring helpers ─────────────────────────────
def score_res(name, r):
    a = np.abs(r)
    if name == "wl1":      # == -base.phi(r) bit-for-bit (W_POT = [1,1,1,3,1] -> x3 on spectral_gap)
        return float(np.average(a, weights=base.W_POT))
    if name == "W":        # worst scaled residual at u=1 (ranking-equivalent to BEAM.worst_scaled for uniform bands)
        return float(a.max())
    if name == "l1":
        return float(a.mean())
    raise ValueError(name)


def _try_res(env, G):
    """Oracle-error policy inside rollouts: an OracleError (already counted by BankEnv) makes the candidate INVALID
    (returns None); the caller reverts and moves on. No 0.0 surrogate is ever scored."""
    try:
        return env.residuals(G)
    except OracleError as e:
        log.warning(f"[oracle] {ORACLE_MODE} error on a candidate -> treated invalid: {e}")
        return None


def _revert(sw):
    return (sw[0], sw[3], sw[2], sw[1])


def _valid_after(G, was_connected, ncc_before):
    """Connectivity rule under conn=reject: stay connected; if the state was already disconnected, do not add components."""
    if was_connected:
        return nx.is_connected(G)
    return nx.number_connected_components(G) <= ncc_before


# ───────────────────────────── rollout ─────────────────────────────
@dataclasses.dataclass
class RolloutCfg:
    method: str                       # random | greedy | value | learned | head | beam
    T: int = 60
    K: int | None = None              # greedy/value/head/beam(k_expand); None = whole pool
    conn: str = "reject"              # reject | legacy
    rng: str = "seeded"               # seeded | legacy
    seed: int = 0                     # protocol seed (candidate-law key)
    score: str = "wl1"                # greedy score / beam rank score
    beam_b: int = 4
    beam_rank_band: str = "u1.0"      # beam legacy ranks by worst_scaled(res, band); u1.0 == W
    legacy_flavor: str = "value"      # for method=head under conn=legacy: 'value' (VAL.value_traj rules) or 'greedy'
    profile: TolProfile = dataclasses.field(default_factory=TolProfile)
    record_traj: bool = True


def rollout(entry, rc: RolloutCfg, policy=None, d0cfg=None, net=None, value_cfg=None, score_fn=None):
    """Run one rollout from the banked G0 of `entry`. Returns (traj_rows, summary).
    score_fn(G, n, res_tol, res_prof) -> float (lower = better), used by method='head'.
    Rows: one per step of ONE path (row_kind='path') — or, for beam, one per depth describing the best-ranked child
    (row_kind='beam_depth'; consecutive rows are NOT one path); beam additionally returns summary['beam_nodes'] (every
    evaluated node with node/parent id + graph hash) and per-band witness paths. summary['hit_oracle_<b>'] = oracle
    calls of this rollout up to and including the first hit."""
    w0, c0, o0 = time.time(), time.process_time(), ORACLE.total
    env = BankEnv(entry); warm = entry["warm_seed"]; tid = entry["target_id"]
    abl = base.Ablation("mlj", k_pe=base.K_PE_DEFAULT, frac_bridge=base.FRAC_BRIDGE_DEFAULT)   # == D0Config().cand_cfg()
    if d0cfg is not None:
        abl = d0cfg.cand_cfg()
    elif value_cfg is not None:
        abl = value_cfg.cand_cfg()
    law = CandidateLaw(rc.rng, rc.seed, tid, abl)
    prof = rc.profile

    G, res = env.reset(warm); G = G.copy(); n = G.number_of_nodes()   # OracleError on G0 propagates (fatal)
    cur_m = dict(env.last_m)                                # metrics of the CURRENT state (noop rows reuse it)
    g0_ok = edge_sha1(G) == entry["g0_sha1"]; cur_h = entry["g0_sha1"]
    resp = res if prof.is_default else prof.res(env.last_m, env.targets)
    rr = random.Random(warm * 17) if (rc.method in ("value", "head") and rc.conn == "legacy") else None
    if rc.method == "beam" and rc.rng == "legacy":
        random.seed(warm)                                   # BEAM.beam_plan reseeds after reset
    first_hit = {b: -1 for b in BANDS}; hit_oracle = {b: -1 for b in BANDS}; hit_node = {b: -1 for b in BANDS}
    hit_oracle_depth = {b: -1 for b in BANDS}
    rows = []

    def mark(step, r_p, node=-1):
        """Called RIGHT AFTER the oracle call that observed r_p: first-observed hit in evaluation order (R2-M05)."""
        for b in BANDS:
            if first_hit[b] < 0 and TB.sat_band(r_p, get_band(b)):
                first_hit[b] = step; hit_oracle[b] = ORACLE.total - o0; hit_node[b] = node

    def depth_done(step):
        """Depth/step-completion cost: oracle calls when the whole step (all children of a beam depth) is done."""
        for b in BANDS:
            if first_hit[b] == step and hit_oracle_depth[b] < 0:
                hit_oracle_depth[b] = ORACLE.total - o0

    def row(step, sw, noop, pool, nb, scored, rej, osel, otraj, m, r_p, oerr=0, gh="", kind="path", node=-1, parent=-1):
        if not rc.record_traj:
            return
        d = {"target_id": tid, "row_kind": kind, "step": step, "noop": int(noop), "node_id": node, "parent_id": parent,
             "a": sw[0] if sw else -1, "b": sw[1] if sw else -1, "c": sw[2] if sw else -1, "d": sw[3] if sw else -1,
             "g_sha1": gh, "pool": pool, "n_bridge": nb, "n_scored": scored, "n_rejected": rej, "oracle_select": osel,
             "oracle_traj": otraj, "oracle_error": oerr, "oracle_cum": ORACLE.total - o0, "oracle": ORACLE_MODE}
        for k in KEYS:
            d[f"m_{k}"] = float(m[k]) if m is not None else float("nan")
        for i, k in enumerate(KEYS):
            d[f"r_{k}"] = float(r_p[i])
        d["W"] = float(np.abs(r_p).max())
        rows.append(d)

    mark(0, resp, 0); depth_done(0); row(0, None, False, 0, 0, 0, 0, 0, 1, cur_m, resp, gh=cur_h, node=0)
    tot_rej = tot_noop = 0; bridge_fracs = []; beam_nodes = None

    if rc.method == "beam":
        tot_rej, tot_noop, bridge_fracs, beam_nodes = _beam(env, G, n, rc, law, mark, row, prof, o0, resp, cur_m,
                                                             depth_done)
    else:
        for t in range(rc.T):
            cands, pe, nb = law.pool(G, n, t)
            if cands:
                bridge_fracs.append(nb / len(cands))
            if not cands and rc.conn == "legacy":
                break
            was_conn = nx.is_connected(G) if rc.conn == "reject" else True
            ncc0 = 1 if was_conn else nx.number_connected_components(G)
            o_sel0 = ORACLE.total; e0 = env.oracle_errors
            sw, scored, rej = _select(env, G, n, res, cands, pe, t, rc, law, rr, was_conn, ncc0,
                                      policy, d0cfg, net, value_cfg, score_fn, prof)
            osel = ORACLE.total - o_sel0
            tot_rej += rej
            if sw is None:
                tot_noop += 1
                mark(t + 1, resp); depth_done(t + 1)
                row(t + 1, None, True, len(cands), nb, scored, rej, osel, 0, cur_m, resp, env.oracle_errors - e0, cur_h)
                continue
            base.apply_swap(G, sw); r_new = _try_res(env, G)
            if r_new is None:                               # policy: failed post-step evaluation -> undo, no-op step
                base.apply_swap(G, _revert(sw)); tot_noop += 1
                mark(t + 1, resp); depth_done(t + 1)
                row(t + 1, None, True, len(cands), nb, scored, rej, osel, 1, cur_m, resp, env.oracle_errors - e0, cur_h)
                continue
            res = r_new; cur_m = dict(env.last_m); cur_h = edge_sha1(G)
            resp = res if prof.is_default else prof.res(env.last_m, env.targets)
            mark(t + 1, resp); depth_done(t + 1)
            row(t + 1, sw, False, len(cands), nb, scored, rej, osel, 1, cur_m, resp, env.oracle_errors - e0, cur_h)

    summ = {"target_id": tid, "warm_seed": warm, "g0_sha1": entry["g0_sha1"], "g0_hash_ok": int(g0_ok),
            "entry_digest": entry["entry_digest"],
            "steps": (rows[-1]["step"] if rows else -1), "n_rejected": tot_rej, "n_noop": tot_noop,
            "oracle_errors": env.oracle_errors, "oracle": ORACLE_MODE,
            "oracle_total": ORACLE.total - o0,
            "bridge_frac_mean": float(np.mean(bridge_fracs)) if bridge_fracs else float("nan"),
            "W_min": float(min(r["W"] for r in rows)) if rows else float("nan"),
            "wall_s": round(time.time() - w0, 3), "cpu_s": round(time.process_time() - c0, 3)}
    if rc.record_traj:   # audit M07: per-row accounting must sum to the rollout totals
        so = int(sum(r["oracle_select"] for r in rows)); st_ = int(sum(r["oracle_traj"] for r in rows))
        summ["oracle_select"] = so; summ["oracle_traj"] = st_
        assert so + st_ == summ["oracle_total"], f"oracle accounting: rows {so}+{st_} != total {summ['oracle_total']}"
        assert int(sum(r["oracle_error"] for r in rows)) == env.oracle_errors, "oracle_error accounting mismatch"
        assert int(sum(r["n_rejected"] for r in rows)) == tot_rej, "rejection accounting mismatch"
        assert int(sum(r["noop"] for r in rows)) == tot_noop, "no-op accounting mismatch"
    for b in BANDS:
        summ[f"hit_{b}"] = first_hit[b]
    for b in BANDS:        # first-OBSERVED hit cost (evaluation order)
        summ[f"hit_oracle_{b}"] = hit_oracle[b]
    for b in BANDS:        # cost when the step / beam depth containing the first hit was completed
        summ[f"hit_oracle_depthdone_{b}"] = hit_oracle_depth[b]
    if beam_nodes is not None:
        par = {nd["node_id"]: nd for nd in beam_nodes}
        for b in BANDS:
            summ[f"hit_node_{b}"] = hit_node[b]
            path, k = [], hit_node[b]
            while k is not None and k >= 0 and k in par:
                path.append(k); k = par[k]["parent_id"]
            summ[f"witness_{b}"] = ">".join(str(x) for x in reversed(path)) if hit_node[b] >= 0 else ""
        summ["beam_nodes"] = beam_nodes
    return rows, summ


def _select(env, G, n, res, cands, pe, t, rc, law, rr, was_conn, ncc0, policy, d0cfg, net, value_cfg, score_fn, prof):
    """Return (swap or None, n_scored, n_rejected)."""
    m = rc.method

    def prof_res(r):
        return r if prof.is_default else prof.res(env.last_m, env.targets)

    if not cands:
        return None, 0, 0
    # ---------- random ----------
    if m == "random":
        if rc.conn == "legacy":
            return cands[random.randrange(len(cands))], 0, 0       # TB.run_traj
        rej = 0
        for i in law.order(len(cands), t):
            sw = cands[i]; base.apply_swap(G, sw); ok = _valid_after(G, was_conn, ncc0); base.apply_swap(G, _revert(sw))
            if ok:
                return sw, 0, rej
            rej += 1
        return None, 0, rej
    # ---------- learned policy ----------
    if m == "learned":
        cfg = d0cfg
        with torch.no_grad():
            X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe), device=DEV)
            An = d0.norm_adj_dev(G, n)
            Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
            h = policy.encode(An, Araw, X)
            cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
            w_t = (torch.ones(5, device=DEV) if cfg.preference else None)
            sc = policy.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf, w_t)
        if rc.conn == "legacy":
            return cands[int(sc.argmax().item())], 0, 0             # TB.run_traj
        rej = 0
        for i in np.argsort(-sc.detach().cpu().numpy(), kind="stable"):
            sw = cands[int(i)]; base.apply_swap(G, sw); ok = _valid_after(G, was_conn, ncc0); base.apply_swap(G, _revert(sw))
            if ok:
                return sw, 0, rej
            rej += 1
        return None, 0, rej
    # ---------- oracle-scored (greedy / value / head) ----------
    if m == "greedy":
        def f(Gc, r):
            return score_res(rc.score, prof_res(r))
        flavor = "greedy"
    elif m == "value":
        def f(Gc, r):
            return VAL.value_of(net, Gc, n, r, value_cfg)
        flavor = "value"
    elif m == "head":
        def f(Gc, r):
            return score_fn(Gc, n, r, prof_res(r))
        flavor = rc.legacy_flavor
    else:
        raise ValueError(m)
    K = rc.K
    if rc.conn == "legacy" and flavor == "greedy":            # d0.greedy_select (global random, no connectivity)
        idxs = range(len(cands))
        if K is not None and K < len(cands):
            idxs = random.sample(range(len(cands)), K)
        best_i, best_s, sc_n = None, 1e9, 0
        for i in idxs:
            sw = cands[i]; base.apply_swap(G, sw); r2 = _try_res(env, G)
            if r2 is None:                                     # oracle error -> candidate invalid
                base.apply_swap(G, _revert(sw)); continue
            s = f(G, r2); base.apply_swap(G, _revert(sw))
            sc_n += 1
            if s < best_s:
                best_s, best_i = s, i
        return (cands[best_i] if best_i is not None else None), sc_n, 0
    if rc.conn == "legacy" and flavor == "value":             # VAL.value_traj rules
        pool = cands if (K is None or len(cands) <= K) else rr.sample(cands, K)
        bestsw, bestv, sc_n, rej = None, 1e9, 0, 0
        for sw in pool:
            base.apply_swap(G, sw)
            if nx.is_connected(G):
                r2 = _try_res(env, G)
                if r2 is not None:
                    v = f(G, r2); sc_n += 1
                    if v < bestv:
                        bestv, bestsw = v, sw
            else:
                rej += 1
            base.apply_swap(G, _revert(sw))
        if bestsw is None:
            bestsw = pool[0]
        return bestsw, sc_n, rej
    # conn=reject: walk the seeded order; skip invalid; score until K valid were scored
    best_sw, best_s, sc_n, rej = None, math.inf, 0, 0
    order = law.order(len(cands), t) if rc.rng == "seeded" else (
        random.sample(range(len(cands)), len(cands)))
    for i in order:
        if K is not None and sc_n >= K:
            break
        sw = cands[i]; base.apply_swap(G, sw)
        if not _valid_after(G, was_conn, ncc0):
            base.apply_swap(G, _revert(sw)); rej += 1; continue
        r2 = _try_res(env, G)
        if r2 is None:
            base.apply_swap(G, _revert(sw)); continue
        s = f(G, r2); base.apply_swap(G, _revert(sw)); sc_n += 1
        if s < best_s:
            best_s, best_sw = s, sw
    return best_sw, sc_n, rej


def _beam(env, G0, n, rc, law, mark, row, prof, o0, resp0, m0, depth_done=lambda s: None):
    """Band-independent beam. Rank by rc.score ('W' legacy) — legacy ranks by worst_scaled(res, beam_rank_band);
    success = ANY evaluated child within band (for W-ranking identical to legacy 'best child within band').
    Empty child set: conn=reject keeps the beam, writes a no-op row and continues (seeded pools differ per step);
    conn=legacy writes the no-op row and stops (BEAM.beam_plan's break). Every evaluated node is recorded with its
    evaluation order and the cumulative oracle count RIGHT AFTER its evaluation; first hits follow evaluation order;
    the rank sort is used only to choose the retained beam (R2-M05)."""
    band_rank = get_band(rc.beam_rank_band)
    ke = rc.K if rc.K is not None else 6

    def rank(r_p):
        if rc.score == "W":
            return BEAM.worst_scaled(r_p, band_rank)
        return score_res(rc.score, r_p)

    nodes = [{"node_id": 0, "parent_id": -1, "depth": 0, "a": -1, "b": -1, "c": -1, "d": -1, "g_sha1": edge_sha1(G0),
              "rank": rank(resp0), "W": float(np.abs(resp0).max()), "kept": 1, "oracle_cum": 1, "eval_order": 0,
              **{f"r_{k}": float(resp0[i]) for i, k in enumerate(KEYS)}}]
    beam = [(G0, 0)]; nid = 1; last_head_r, last_head_m = resp0, m0; eorder = 0
    tot_rej = tot_noop = 0; bfr = []
    for t in range(rc.T):
        children = []; o_sel0 = ORACLE.total; e0 = env.oracle_errors; rej = 0; pool_sz = 0; nb_sum = 0
        for bi, (Gb, pid) in enumerate(beam):
            cands, _pe, nb = law.pool(Gb, n, t, sub=bi, stream="beam_pool")
            if not cands:
                continue
            pool_sz += len(cands); nb_sum += nb; bfr.append(nb / len(cands))

            def add(sw, r):
                nonlocal nid, eorder
                r_p = r if prof.is_default else prof.res(env.last_m, env.targets)
                eorder += 1
                mark(t + 1, r_p, nid)                         # first-observed hit, at evaluation time
                children.append((Gb.copy(), rank(r_p), r_p, dict(env.last_m), sw, nid, pid, eorder,
                                 ORACLE.total - o0)); nid += 1

            if rc.conn == "legacy":
                pool = cands if len(cands) <= ke else random.sample(cands, ke)
                for sw in pool:                               # BEAM.beam_plan: oracle BEFORE connectivity check
                    base.apply_swap(Gb, sw); r = _try_res(env, Gb); conn = nx.is_connected(Gb)
                    if r is not None and conn:
                        add(sw, r)
                    elif r is not None:
                        rej += 1
                    base.apply_swap(Gb, _revert(sw))
            else:
                was_conn = nx.is_connected(Gb); ncc0 = 1 if was_conn else nx.number_connected_components(Gb)
                order = law.order(len(cands), t, sub=bi, stream="beam_order") if rc.rng == "seeded" else \
                    random.sample(range(len(cands)), len(cands))
                took = 0
                for i in order:
                    if took >= ke:
                        break
                    sw = cands[i]; base.apply_swap(Gb, sw)
                    if not _valid_after(Gb, was_conn, ncc0):
                        base.apply_swap(Gb, _revert(sw)); rej += 1; continue
                    r = _try_res(env, Gb)
                    if r is not None:
                        add(sw, r); took += 1
                    base.apply_swap(Gb, _revert(sw))
        tot_rej += rej
        if not children:
            tot_noop += 1         # no new node: band status unchanged (hits were marked when observed)
            row(t + 1, None, True, pool_sz, nb_sum, 0, rej, ORACLE.total - o_sel0, 0, last_head_m, last_head_r,
                env.oracle_errors - e0, "", "beam_depth")
            if rc.conn == "legacy":
                break
            continue
        depth_done(t + 1)
        children.sort(key=lambda x: x[1])                     # rank: ONLY for choosing the retained beam
        keep = {ch[5] for ch in children[:rc.beam_b]}
        for ch in children:
            nodes.append({"node_id": ch[5], "parent_id": ch[6], "depth": t + 1, "a": ch[4][0], "b": ch[4][1],
                          "c": ch[4][2], "d": ch[4][3], "g_sha1": edge_sha1(ch[0]), "rank": float(ch[1]),
                          "W": float(np.abs(ch[2]).max()), "kept": int(ch[5] in keep), "oracle_cum": ch[8],
                          "eval_order": ch[7],
                          **{f"r_{k}": float(ch[2][i]) for i, k in enumerate(KEYS)}})
        hd = children[0]; last_head_r, last_head_m = hd[2], hd[3]
        row(t + 1, hd[4], False, pool_sz, nb_sum, len(children), rej, ORACLE.total - o_sel0, 0, hd[3], hd[2],
            env.oracle_errors - e0, edge_sha1(hd[0]), "beam_depth", hd[5], hd[6])
        beam = [(c[0], c[5]) for c in children[:rc.beam_b]]
    return tot_rej, tot_noop, bfr, nodes


# ───────────────────────────── per-(seed, method) outputs ─────────────────────────────
def out_prefix(exp, tag, seed, label):
    return RES / f"{exp}_{tag}_seed{seed}_{label}"


def band_rows_from_summaries(summs, meta):
    nT = len(summs); out = []
    for b in BANDS:
        s = sum(1 for x in summs if x[f"hit_{b}"] >= 0)
        out.append({**meta, "band": b, "n_targets": nT, "n_sat": s, "sat_rate": round(100 * s / max(nT, 1), 1)})
    return out


# ───────────────────────────── self-test (G0 injection + legacy reproduction) ─────────────────────────────
def _capture_legacy(fn):
    """Run legacy fn() with base.SwapEnv -> _RecordingEnv and CALL_LOG on. Returns (result, entry-like capture, log)."""
    global CALL_LOG
    orig = base.SwapEnv; _RecordingEnv.instances = []; CALL_LOG = []
    base.SwapEnv = _RecordingEnv
    try:
        out = fn()
    finally:
        base.SwapEnv = orig
    calls = CALL_LOG; CALL_LOG = None
    env, sd = _RecordingEnv.instances[0]
    return out, env.captured[sd], sd, calls


def _run_new(entry, rc, **kw):
    global CALL_LOG
    CALL_LOG = []
    try:
        rows, summ = rollout(entry, rc, **kw)
    finally:
        calls = CALL_LOG; CALL_LOG = None
    return rows, summ, calls


def _cmp_calls(old, new, prefix=False):
    """Compare oracle-call sequences: same graphs (edge hash) in the same order + max |residual diff|.
    prefix=True: only the common prefix must match (used for beam, whose legacy planner stops at its own band)."""
    m = min(len(old), len(new)); first_g = next((i for i in range(m) if old[i][0] != new[i][0]), None)
    maxd = max((max(abs(a - b) for a, b in zip(old[i][1], new[i][1])) for i in range(m)), default=0.0)
    same_len = prefix or len(old) == len(new)
    return {"n_old": len(old), "n_new": len(new), "compared": m, "first_graph_divergence": first_g,
            "max_res_diff": maxd, "identical": (same_len and m > 0 and first_g is None and maxd == 0.0)}


def selftest(seed=9000, T=10, K=8, target_id=0, oracle="dense", bank_dir=None):
    """(1) G0 injection hash check, (2) instrumented candidates == base.candidates_for, (3) legacy reproduction of
    TB.run_traj greedy/random/learned, VAL.value_traj and BEAM.beam_plan with conn=legacy, rng=legacy."""
    results = {}
    targets = e37.sample_targets(target_id + 1, seed=SPLITS["eval"]["target_seed"](seed))
    tgt = targets[target_id]; spec = base.make_spec(tgt)
    sd = SPLITS["eval"]["warm_seed"](seed, target_id)
    prev = ORACLE_MODE
    set_oracle(oracle)
    try:
        cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T

        def entry_from(cap, s):
            return make_entry(seed, "eval", target_id, tgt, s, cap["graph"], cap["py_rng"], cap["np_rng"])

        # greedy (wl1 == legacy phi)
        old, cap, s, oc = _capture_legacy(lambda: TB.run_traj("greedy", spec, cfg, sd, greedy_k=K))
        e = entry_from(cap, s)
        env = BankEnv(e); G, _ = env.reset(e["warm_seed"])
        results["g0_injection_hash_ok"] = (edge_sha1(G) == e["g0_sha1"] and
                                           order_sha1(graph_to_record(G)) == e["g0_order_sha1"])
        results["candidates_instrumented_ok"] = check_candidates_instrumented(G, cfg.cand_cfg())
        rows, _s, nc = _run_new(e, RolloutCfg("greedy", T=T, K=K, conn="legacy", rng="legacy", score="wl1"))
        newtraj = [np.array([r[f"r_{k}"] for k in KEYS], np.float32) for r in rows]
        results["greedy_traj_equal"] = (len(old) == len(newtraj) and all(np.array_equal(a, b) for a, b in zip(old, newtraj)))
        results["greedy_calls"] = _cmp_calls(oc, nc)
        # random
        old, cap, s, oc = _capture_legacy(lambda: TB.run_traj("random", spec, cfg, sd))
        rows, _s, nc = _run_new(entry_from(cap, s), RolloutCfg("random", T=T, conn="legacy", rng="legacy"))
        newtraj = [np.array([r[f"r_{k}"] for k in KEYS], np.float32) for r in rows]
        results["random_traj_equal"] = (len(old) == len(newtraj) and all(np.array_equal(a, b) for a, b in zip(old, newtraj)))
        results["random_calls"] = _cmp_calls(oc, nc)
        # learned (untrained, seeded policy)
        lcfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True); lcfg.T = T
        torch.manual_seed(0); pol = d0.D0Policy(4 + lcfg.k_pe, lcfg).to(DEV)
        old, cap, s, oc = _capture_legacy(lambda: TB.run_traj("learned", spec, lcfg, sd, policy=pol))
        rows, _s, nc = _run_new(entry_from(cap, s), RolloutCfg("learned", T=T, conn="legacy", rng="legacy"),
                                policy=pol, d0cfg=lcfg)
        newtraj = [np.array([r[f"r_{k}"] for k in KEYS], np.float32) for r in rows]
        results["learned_traj_equal"] = (len(old) == len(newtraj) and all(np.array_equal(a, b) for a, b in zip(old, newtraj)))
        results["learned_calls"] = _cmp_calls(oc, nc)
        # value (untrained, seeded net), K=6 as unified
        vcfg = d0.D0Config(encoder="gcn", pe="none"); vcfg.T = T
        torch.manual_seed(0); net = VAL.ValueNet(4, vcfg).to(DEV)
        old, cap, s, oc = _capture_legacy(lambda: VAL.value_traj(net, spec, vcfg, sd, get_band(TRAIN_BAND), value_k=6))
        rows, _s, nc = _run_new(entry_from(cap, s), RolloutCfg("value", T=T, K=6, conn="legacy", rng="legacy"),
                                net=net, value_cfg=vcfg)
        newtraj = [np.array([r[f"r_{k}"] for k in KEYS], np.float32) for r in rows]
        results["value_traj_equal"] = (len(old) == len(newtraj) and all(np.array_equal(a, b) for a, b in zip(old, newtraj)))
        results["value_calls"] = _cmp_calls(oc, nc)
        # beam (legacy per-band planner at u0.1, short horizon) vs band-independent beam ranked at u0.1
        Tb = max(2, min(T, 3))
        old, cap, s, oc = _capture_legacy(lambda: BEAM.beam_plan(spec, get_band("u0.1"), Tb, b=4, k_expand=6, seed=sd))
        rows, summ, nc = _run_new(entry_from(cap, s), RolloutCfg("beam", T=Tb, K=6, conn="legacy", rng="legacy",
                                                                 score="W", beam_rank_band="u0.1"))
        # legacy beam_plan stops at its band hit, and re-evaluates the final beam (<= b extra calls) when not hit
        results["beam_bool_equal"] = (bool(old) == (summ["hit_u0.1"] >= 0))
        results["beam_calls"] = _cmp_calls(oc, nc, prefix=True)
        results["beam_calls"]["extra_old_calls"] = len(oc) - len(nc)
    finally:
        set_oracle(prev)
    return results


def selftest_stochastic(seed=9000, T=10, K=8, target_id=0):
    """Same greedy comparison under the (stochastic) strict eigsh oracle: report where the two runs first diverge."""
    prev = ORACLE_MODE; set_oracle("eigsh")
    try:
        return _selftest_stochastic(seed, T, K, target_id)
    finally:
        set_oracle(prev)


def _selftest_stochastic(seed, T, K, target_id):
    targets = e37.sample_targets(target_id + 1, seed=SPLITS["eval"]["target_seed"](seed))
    tgt = targets[target_id]; spec = base.make_spec(tgt); sd = SPLITS["eval"]["warm_seed"](seed, target_id)
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    old, cap, s, oc = _capture_legacy(lambda: TB.run_traj("greedy", spec, cfg, sd, greedy_k=K))
    e = make_entry(seed, "eval", target_id, tgt, s, cap["graph"], cap["py_rng"], cap["np_rng"])
    rows, _s, nc = _run_new(e, RolloutCfg("greedy", T=T, K=K, conn="legacy", rng="legacy", score="wl1"))
    newtraj = [np.array([r[f"r_{k}"] for k in KEYS], np.float32) for r in rows]
    first_div = next((i for i, (a, b) in enumerate(zip(old, newtraj)) if not np.array_equal(a, b)), None)
    return {"first_residual_divergence_step": first_div, "calls": _cmp_calls(oc, nc)}


def selftest_failures(r):
    """B01: every deterministic check must hold; returns the list of failed check names (empty = pass)."""
    bad = [k for k, v in r.items() if k.endswith(("_ok", "_equal")) and v is not True]
    bad += [k for k, v in r.items() if k.endswith("_calls") and not (isinstance(v, dict) and v.get("identical") is True)]
    need = {"g0_injection_hash_ok", "candidates_instrumented_ok", "greedy_traj_equal", "random_traj_equal",
            "learned_traj_equal", "value_traj_equal", "beam_bool_equal", "greedy_calls", "random_calls", "learned_calls",
            "value_calls", "beam_calls"}
    bad += [f"missing:{k}" for k in sorted(need - set(r))]
    return bad


def _smoke_extra(bd):
    """M07 (beam no-op continuation + accounting), M09 (validation negative tests + round trip)."""
    ok = True
    e = load_bank(9000, "eval", 1, bd, build_if_missing=False)[0]
    # M09: round trip serialize -> deserialize -> copy -> reset
    env = BankEnv(e); G, _ = env.reset(e["warm_seed"]); G2, _ = env.reset(e["warm_seed"])
    ok &= graph_to_record(graph_from_record(e["graph"])) == e["graph"] and edge_sha1(G2) == e["g0_sha1"]
    # M09: tampered entries / bad eps are refused
    for field, val in (("target", {**e["target"], "modularity": float("inf")}), ("warm_seed", e["warm_seed"] + 1),
                       ("oracle_id", "dense:xxxx")):
        bad = dict(e); bad[field] = val
        try:
            validate_entry(bad, "smoke"); ok = False; log.error(f"[smoke] tampered {field} NOT refused")
        except RuntimeError:
            pass
    try:
        TolProfile.parse("x", "0.05,0.3,inf,0.03,0.05"); ok = False
    except ValueError:
        pass
    # M07: an empty pool at step 0 -> reject mode keeps the beam, writes a no-op row and continues; legacy stops
    orig = CandidateLaw.pool

    def pool0(self, G, n, step, sub=0, stream="pool"):
        return ([], None, 0) if step == 0 else orig(self, G, n, step, sub, stream)
    CandidateLaw.pool = pool0
    try:
        rows, sm = rollout(e, RolloutCfg("beam", T=2, K=2, conn="reject", rng="seeded", seed=9000, score="W"))
        ok &= [r["noop"] for r in rows] == [0, 1, 0] and sm["n_noop"] == 1 and len(sm["beam_nodes"]) > 1
        rows_l, sm_l = rollout(e, RolloutCfg("beam", T=2, K=2, conn="legacy", rng="seeded", seed=9000, score="W"))
        ok &= [r["noop"] for r in rows_l] == [0, 1]
    finally:
        CandidateLaw.pool = orig
    # R2-M05 toy: G0 = 1 oracle call; child 1 (evaluated first) satisfies u0.1 with W=0.09; child 2 satisfies with a
    # better rank (W=0.05). First-observed hit must be node 1 at oracle 2; depth completion at oracle 3.
    global _try_res
    real = _try_res; seq = [np.full(5, 0.09, np.float32), np.full(5, 0.05, np.float32)]

    def fake(env, G):
        ORACLE.hit(); env.last_m = {k: 0.0 for k in KEYS}
        return seq.pop(0) if seq else np.full(5, 9.0, np.float32)
    _try_res = fake
    try:
        _rows, sm = rollout(e, RolloutCfg("beam", T=1, K=2, beam_b=1, conn="reject", rng="seeded", seed=9000, score="W"))
    finally:
        _try_res = real
    toy = (sm["hit_u0.1"] == 1 and sm["hit_node_u0.1"] == 1 and sm["hit_oracle_u0.1"] == 2
           and sm["hit_oracle_depthdone_u0.1"] == 3 and sm["witness_u0.1"] == "0>1"
           and [n["oracle_cum"] for n in sm["beam_nodes"]] == [1, 3, 2])
    log.info(f"[smoke] R2-M05 first-observed-hit toy: {toy} "
             f"({ {k: sm[k] for k in ('hit_node_u0.1', 'hit_oracle_u0.1', 'hit_oracle_depthdone_u0.1', 'witness_u0.1')} })")
    # R2-M04: every planned derived seed (eval/train seeds 0-19 and 9000, calib 0-9) is distinct
    plan = [(sp, sd, k) for sd in list(range(20)) + [9000] for sp, k in (("eval", 20), ("train", 12))]
    plan += [("calib", sd, 20) for sd in range(10)]
    nchk = check_derived_seeds(plan)
    log.info(f"[smoke] R2-M04 derived seeds distinct over {nchk} planned entries")
    log.info(f"[smoke] M07/M09 extra checks: {ok}")
    return ok and toy


# ───────────────────────────── CLI ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="", choices=["", "build-bank", "selftest"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", type=str, default="eval", choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--oracle", type=str, default="dense", choices=ORACLE_CHOICES)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inject-fail", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    set_oracle(a.oracle)
    if a.smoke:
        setup_logging(LOGS / "mlj_protocol_r_mlj_smoke.log")
        bd = Path(a.bank_dir) if a.bank_dir else (RES / "g0bank_r_mlj_smoke")
        ents = build_bank(9000, "eval", 2, bd)
        ents2 = load_bank(9000, "eval", 2, bd, build_if_missing=False)
        assert [e["g0_sha1"] for e in ents] == [e["g0_sha1"] for e in ents2]
        env = BankEnv(ents2[0]); G, _ = env.reset(ents2[0]["warm_seed"])
        assert edge_sha1(G) == ents2[0]["g0_sha1"], "G0 injection hash mismatch"
        # a bank built under one oracle must refuse the other
        set_oracle("eigsh")
        try:
            _check_bank_oracle(_read_bank(bank_file(9000, "eval", bd, oracle=a.oracle)), Path("x")); refused = False
        except RuntimeError:
            refused = True
        set_oracle(a.oracle)
        log.info(f"[smoke] bank oracle mismatch refused: {refused}")
        # strict oracle: an eigensolver failure must raise, not return 0.0
        G_bad = nx.path_graph(3); G_bad.add_edge(0, 2)
        try:
            orig = np.linalg.eigvalsh
            np.linalg.eigvalsh = lambda *_a, **_k: (_ for _ in ()).throw(np.linalg.LinAlgError("forced"))
            spectral_gap_dense(G_bad); raised = False
        except OracleError:
            raised = True
        finally:
            np.linalg.eigvalsh = orig
        log.info(f"[smoke] dense failure raises OracleError: {raised}")
        ok = refused and raised and _smoke_extra(bd)
        for orc in ("dense", "seeded_eigsh"):
            r = selftest(seed=9000, T=4, K=4, oracle=orc)
            log.info(f"[smoke] selftest[{orc}]: {json.dumps(r, default=str)}")
            ok = ok and not selftest_failures(r)
        log.info("SMOKE OK" if ok else "SMOKE FAILED")
        sys.exit(0 if ok else 1)
    if a.cmd == "build-bank":
        if a.seed is None:
            ap.error("--seed is required")
        setup_logging(LOGS / f"mlj_bank_r_mlj_seed{a.seed}_{a.split}.log")
        ents = build_bank(a.seed, a.split, a.n, a.bank_dir)
        log.info(f"[bank] seed{a.seed} {a.split}: {len(ents)} entries -> {bank_file(a.seed, a.split, a.bank_dir)}")
        return
    if a.cmd == "selftest":
        if a.seed is None:
            ap.error("--seed is required")
        setup_logging(LOGS / f"mlj_selftest_r_mlj_seed{a.seed}.log")
        failed = {}
        for orc in ("dense", "seeded_eigsh"):
            r = selftest(seed=a.seed, T=a.T, K=a.K, oracle=orc)
            if a.inject_fail:                      # test hook (B01): prove a false check yields a nonzero exit
                r["greedy_traj_equal"] = False
            log.info(f"[selftest deterministic oracle {orc}] {json.dumps(r, indent=1, default=str)}")
            bad = selftest_failures(r)
            if bad:
                failed[orc] = bad
        r2 = selftest_stochastic(seed=a.seed, T=a.T, K=a.K)   # reported only: eigsh is stochastic by design
        log.info(f"[selftest stochastic eigsh oracle — informational, not a pass/fail check] "
                 f"{json.dumps(r2, indent=1, default=str)}")
        if failed:
            log.error(f"SELFTEST FAILED: {failed}")
            sys.exit(1)
        log.info("SELFTEST PASSED (all deterministic checks)")
        return
    ap.error("give a command (build-bank | selftest) or --smoke")


if __name__ == "__main__":
    main()
