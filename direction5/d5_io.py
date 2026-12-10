"""
d5_io.py — shared IO conventions for direction5 experiments (checkpoints, manifests, self-describing CSVs).

Goal: as many diverse experiments run, keep results UNAMBIGUOUS and models RELOADABLE.

Layout (all under direction5/results/):
    <exp>_<tag>_seed<S>.csv          per-seed results (self-describing: exp,tag,seed,band,+knobs,+metrics)
    <exp>_<tag>_summary.csv          aggregated mean (+sd if provided)
    <exp>_<tag>_raw.csv              all per-seed rows concatenated
    manifests/<exp>_<tag>.json       full hyperparams + git commit + timestamp (written at run start)
    checkpoints/<exp>_<tag>_seed<S>_band<B>.pt   learned model weights + metadata (learned exps only)

Conventions:
  - tag groups one run configuration (e.g. "fiedler", "dense", "var", "" for default).
  - EVERY per-seed CSV row carries id columns (exp, tag, seed, band) + the config knobs, so a stray
    CSV is interpretable on its own. Use meta_cols() to get the standard id/knob dict.
  - Checkpoints store {"state_dict", exp, tag, seed, band, git, meta} — reload with load_checkpoint().
  - Never rename/remove existing CSV columns (breaks old aggregate); only ADD columns.
"""
import json, subprocess, time
from pathlib import Path
import torch

ROOT = Path(__file__).parent
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
CKPT = RES / "checkpoints"; CKPT.mkdir(exist_ok=True)
MANI = RES / "manifests"; MANI.mkdir(exist_ok=True)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT)).decode().strip()
    except Exception:
        return "nogit"


def run_id(exp, tag=""):
    return f"{exp}_{tag}" if tag else exp


def save_manifest(exp, tag, params):
    """Write a JSON manifest (all hyperparams + git commit + timestamp) at run start. Idempotent."""
    m = {"exp": exp, "tag": tag or "(default)", "git": git_commit(),
         "time": time.strftime("%Y-%m-%d %H:%M:%S"), "params": {k: (str(v) if not isinstance(v, (int, float, str, bool, list)) else v)
                                                                 for k, v in params.items()}}
    p = MANI / f"{run_id(exp, tag)}.json"
    try:
        p.write_text(json.dumps(m, indent=2, default=str))
    except Exception as e:
        print(f"[d5_io] manifest write failed: {e}")
    return p


def meta_cols(exp, tag, seed, **knobs):
    """Standard id + knob columns to embed in every result row (self-describing CSV)."""
    d = {"exp": exp, "tag": tag or "", "seed": seed, "git": git_commit()}
    d.update(knobs)
    return d


def ckpt_path(exp, tag, seed, band):
    return CKPT / f"{run_id(exp, tag)}_seed{seed}_band{band}.pt"


def save_checkpoint(model, exp, tag, seed, band, meta=None):
    """Save a learned model's weights + metadata so it can be reloaded exactly. Never raises."""
    p = ckpt_path(exp, tag, seed, band)
    try:
        sd = model.state_dict() if hasattr(model, "state_dict") else model   # model or raw dict (e.g. calibration)
        torch.save({"state_dict": sd, "exp": exp, "tag": tag, "seed": seed, "band": band,
                    "git": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "meta": meta or {}}, p)
    except Exception as e:
        print(f"[d5_io] checkpoint save failed ({p.name}): {e}")
    return p


def load_checkpoint(exp, tag, seed, band, map_location="cpu"):
    p = ckpt_path(exp, tag, seed, band)
    return torch.load(p, map_location=map_location) if p.exists() else None
