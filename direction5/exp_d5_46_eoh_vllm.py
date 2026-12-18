import argparse, logging, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp_d5_27_eoh_scoring as E27
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-46"); R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
FEAT_KEYS = "d_a,d_b,d_c,d_d (degrees of the four swap nodes), delta_r (closed-form change of assortativity), fied_ab,fied_cd,fied_prod (Fiedler differences), worst_now (current worst scaled residual), n,m"

SYS = ("You are evolving a cheap Python scoring function for graph double-edge-swap candidates. "
       "The function signature MUST be exactly `def score(feat):` and return a float (higher = pick this swap). "
       f"`feat` is a dict with keys: {FEAT_KEYS}. NO residual recomputation allowed (only these cheap features). "
       "Return ONLY the function code in a ```python code block, no explanation.")


def _extract(text):
    m = re.search(r"```(?:python)?\s*(def score\(feat\):.*?)```", text, re.DOTALL)
    src = m.group(1) if m else (text[text.find("def score(feat):"):] if "def score(feat):" in text else None)
    if not src: return None
    src = src.strip()
    lines = src.splitlines(); out = []
    for ln in lines:
        out.append(ln)
    return "\n".join(out)


def _prompt(parents):
    body = "\n".join(f"# agreement@m={s:.3f}\n{src}" for src, s in parents[:3])
    return (f"{SYS}\n\nHere are current best scoring functions (with their agreement@m, higher better):\n\n{body}\n\n"
            "Propose ONE NEW `def score(feat):` that is DIFFERENT and likely scores higher (combine/mutate ideas, "
            "use delta_r and degree spread creatively). Return only the code block.")


def _load_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return tok, model


def _hf_generate(tok, model, prompts, max_new=512, temp=0.8, top_p=0.95):
    import torch
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp,
                             top_p=top_p, pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(gen, skip_special_tokens=True)


def run(pop, gen, n_targets, band_name, tag, n_states=200):
    t0 = time.time()
    tok, model = _load_hf()
    targets = E27.e37.sample_targets(n_targets, seed=1042)
    band = E27.get_band(band_name)
    pool = E27.build_eval_pool(targets, band, n_states=n_states, k_cand=16, seed=0)
    log.info(f"eval pool: {len(pool)} states ({time.time()-t0:.0f}s)")
    def ev(src):
        try: return float(E27.evaluate_scorer(E27._compile(src), pool, m=3)[0])
        except Exception: return -1.0
    population = [(src, ev(src)) for src in E27.SEED_SOURCE.values()]
    population.sort(key=lambda x: -x[1])
    history = [dict(gen=0, best=population[0][1], src=population[0][0])]
    for g in range(1, gen + 1):
        prompts = [_prompt(population) for _ in range(pop)]
        outs = _hf_generate(tok, model, prompts)
        new = []
        for text in outs:
            src = _extract(text)
            if src and "def score(feat):" in src:
                s = ev(src)
                if s > -1.0: new.append((src, s))
        population = sorted(population + new, key=lambda x: -x[1])[:pop]
        best = population[0]
        log.info(f"[gen {g}/{gen}] valid new: {len(new)}, best agreement@m={best[1]:.3f} ({time.time()-t0:.0f}s)")
        history.append(dict(gen=g, best=best[1], src=best[0]))
    df = pd.DataFrame([dict(gen=h["gen"], best_agreement=round(h["best"], 3)) for h in history])
    df.to_csv(R/f"exp_d5_46_{tag}.csv", index=False)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=10); ap.add_argument("--gen", type=int, default=6)
    ap.add_argument("--n-targets", type=int, default=24); ap.add_argument("--band", type=str, default="u0.3")
    ap.add_argument("--tag", type=str, default="eoh"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: pop=3, gen=1, n_targets=4, n_states=48"); run(3, 1, 4, "u0.3", "smoke", n_states=48); return
    log.info(f"EoH vLLM: pop={a.pop} gen={a.gen} targets={a.n_targets} band={a.band}")
    run(a.pop, a.gen, a.n_targets, a.band, a.tag)


if __name__ == "__main__":
    main()
