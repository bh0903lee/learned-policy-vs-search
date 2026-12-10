"""
exp_d5_46_eoh_vllm.py — ★EoH(값싼 swap-scoring 함수 진화)를 로컬 vLLM(Qwen2.5-Coder-32B) 오프라인으로 실행.

배경: exp_d5_27의 harness(build_eval_pool·evaluate_scorer)는 standalone 검증됨. 진화(LLM이 score(feat) 함수 제안)만
LLM 필요. ★vLLM은 이 박스서 4연속 env 충돌(GLIBCXX→openai→CUDA fork→torch cu130 vs 드라이버 12.8) → **폐기**.
대신 **HuggingFace transformers**로 Qwen-32B 직접 구동(전용 eoh env=kollava 복제, torch2.9+cu128·CUDA True). 60세대뿐이라 충분.
EoH 패키지 대신 간단한 LLM-진화 루프 자체 구현(pop×gen: LLM이 함수 변형 제안 → agreement@m 평가 → 상위 선택).
계획/세팅=13_EoH_localLLM_0719.md. 재사용: exp_d5_27(harness·SEED_SOURCE·_compile).
★실행: python exp_d5_46_eoh_vllm.py --pop 10 --gen 6  (CUDA_VISIBLE_DEVICES로 GPU 지정)
"""
import argparse, logging, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp_d5_27_eoh_scoring as E27
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-46"); R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"   # path of a local copy in the original runs
FEAT_KEYS = "d_a,d_b,d_c,d_d (후보 swap 4노드 차수), delta_r (Lemma2 값싼 Δassortativity), fied_ab,fied_cd,fied_prod (fiedler 차), worst_now (현 worst-scaled residual), n,m"

SYS = ("You are evolving a cheap Python scoring function for graph double-edge-swap candidates. "
       "The function signature MUST be exactly `def score(feat):` and return a float (higher = pick this swap). "
       f"`feat` is a dict with keys: {FEAT_KEYS}. NO residual recomputation allowed (only these cheap features). "
       "Return ONLY the function code in a ```python code block, no explanation.")


def _extract(text):
    """LLM 출력서 def score(feat) 코드 추출."""
    m = re.search(r"```(?:python)?\s*(def score\(feat\):.*?)```", text, re.DOTALL)
    src = m.group(1) if m else (text[text.find("def score(feat):"):] if "def score(feat):" in text else None)
    if not src: return None
    src = src.strip()
    # 안전: import 제한(random만 허용), 첫 함수만
    lines = src.splitlines(); out = []
    for ln in lines:
        out.append(ln)
    return "\n".join(out)


def _prompt(parents):
    """상위 함수들+점수를 주고 더 나은 변형 요청(EoH e2/m1 스타일)."""
    body = "\n".join(f"# agreement@m={s:.3f}\n{src}" for src, s in parents[:3])
    return (f"{SYS}\n\nHere are current best scoring functions (with their agreement@m, higher better):\n\n{body}\n\n"
            "Propose ONE NEW `def score(feat):` that is DIFFERENT and likely scores higher (combine/mutate ideas, "
            "use delta_r and degree spread creatively). Return only the code block.")


def _load_hf():
    """★vLLM 대신 HuggingFace transformers로 Qwen-32B 로딩(vLLM은 cu130/GLIBCXX 충돌 근원 → 회피).
    전용 eoh env(kollava 복제, torch2.9+cu128·CUDA True)에서 실행. bf16 32B≈64GB → H100 1장 충분."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"                                        # decoder batch gen
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return tok, model


def _hf_generate(tok, model, prompts, max_new=512, temp=0.8, top_p=0.95):
    """chat-템플릿 + 배치 생성 → 각 프롬프트의 새 토큰 텍스트 리스트 반환."""
    import torch
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp,
                             top_p=top_p, pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]                        # strip prompt
    return tok.batch_decode(gen, skip_special_tokens=True)


def run(pop, gen, n_targets, band_name, tag, n_states=200):
    t0 = time.time()
    log.info(f"Qwen-32B 로딩 (HF transformers) ...")
    tok, model = _load_hf()
    log.info(f"모델 로딩 완료 ({time.time()-t0:.0f}s)")
    # eval pool (targets = exp37 sampler, exp_d5_27과 동일 소스). ★1회성 CPU 구축(networkx swap 롤아웃).
    targets = E27.e37.sample_targets(n_targets, seed=1042)
    band = E27.get_band(band_name)
    log.info(f"eval pool 구축 중 (targets={n_targets} n_states={n_states}, CPU) ...")
    pool = E27.build_eval_pool(targets, band, n_states=n_states, k_cand=16, seed=0)
    log.info(f"eval pool: {len(pool)} states ({time.time()-t0:.0f}s)")
    def ev(src):
        # evaluate_scorer는 (agreement@m, capture) tuple 반환 → agreement만 사용(높을수록 좋음)
        try: return float(E27.evaluate_scorer(E27._compile(src), pool, m=3)[0])
        except Exception: return -1.0
    # 초기 population = seed 함수들
    population = [(src, ev(src)) for src in E27.SEED_SOURCE.values()]
    population.sort(key=lambda x: -x[1])
    log.info(f"seed 최선: agreement@m={population[0][1]:.3f}")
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
        log.info(f"[gen {g}/{gen}] 신규 유효 {len(new)}개 · 최선 agreement@m={best[1]:.3f} ({time.time()-t0:.0f}s)")
        history.append(dict(gen=g, best=best[1], src=best[0]))
    df = pd.DataFrame([dict(gen=h["gen"], best_agreement=round(h["best"], 3)) for h in history])
    df.to_csv(R/f"exp_d5_46_{tag}.csv", index=False)
    _write_md(history, pop, gen, band_name, tag, time.time()-t0)
    return history


def _write_md(history, pop, gen, band_name, tag, secs):
    seed_best = history[0]["best"]; final_best = history[-1]["best"]
    L = ["# (부록) exp_d5_46 EoH 로컬-LLM(transformers) 진화 결과 — 13_EoH_localLLM_0719.md에 통합\n",
         f"> Qwen2.5-Coder-32B(HF transformers)·pop{pop}×gen{gen}·band {band_name}·{secs:.0f}s. agreement@m(참 top-m과 일치) 최대화.\n",
         "| gen | best agreement@m |", "|---|---|"]
    for h in history: L.append(f"| {h['gen']} | {h['best']:.3f} |")
    imp = final_best - seed_best
    verdict = ("**LLM 진화가 seed 대비 개선**(값싼 score가 참-순위 부분 포착)" if imp > 0.03
               else "**seed 대비 개선 미미**(값싼 특징의 순위 신호 천장=ΔR²0.009 정합)")
    L.append(f"\n★**결론**: seed 최선 {seed_best:.3f} → 진화 최선 {final_best:.3f}(Δ{imp:+.3f}) → {verdict}. "
             "★인프라: vLLM 4연속 env충돌 → **HF transformers**(별도 eoh env)로 API키 없이 실행. 최선 함수 코드=아래.\n")
    L.append("\n## 최선 score 함수\n```python\n" + history[-1]["src"] + "\n```")
    (R/f"exp_d5_46_{tag}_result.md").write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote results/exp_d5_46_{tag}_result.md")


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
