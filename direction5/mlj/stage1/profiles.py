"""A4 independent calibration profiles and frozen long-trajectory prefixes."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mlj.stage1 import common as C, runner
P=C.P

def normalize_shape(shape,sigma,reference=None):
    a=np.asarray(shape,float); s=np.asarray(sigma,float)
    ref=np.asarray(P.TOL_VEC if reference is None else reference,float)
    if any(x.shape!=(5,) or not np.isfinite(x).all() or (x<=0).any() for x in (a,s,ref)):
        raise ValueError('Shapes, sigma and reference must have five finite positive coordinates')
    return a*np.exp(np.log(ref/s).mean()-np.log(a/s).mean())

def permutations(vector,seed=8000,count=3):
    v=tuple(map(float,vector)); choices=sorted(set(itertools.permutations(v))-{v})
    if count<0 or len(choices)<count: raise ValueError('Insufficient distinct nonidentity permutations')
    ids=np.random.default_rng(seed).choice(len(choices),count,replace=False)
    return [np.asarray(choices[i]) for i in ids]

def calibrate(seed=8000,n=200,permutation_seed=8000):
    if n<2: raise ValueError('ddof=1 calibration requires at least two targets')
    rows=[]
    for i in range(n):
        target,meta=P.sample_target_ss('calib',seed,i)
        rows.append({'seed':seed,'split':'calib','target_id':i,**target,**meta})
    df=pd.DataFrame(rows); sigma=df[list(P.KEYS)].std(ddof=1).to_numpy()
    base=np.asarray(P.TOL_VEC)
    prof={'base':base,'sigma':normalize_shape(sigma,sigma), 'equal':normalize_shape(np.ones(5),sigma)}
    # Permute relative tolerance ratios, then convert back to physical units.
    for i,ratio in enumerate(permutations(base/sigma,permutation_seed,3)):
        prof[f'perm{i+1}']=normalize_shape(ratio*sigma,sigma)
    return df,{'sigma':sigma.tolist(),'ddof':1,'split':'calib','seed':seed,'n':n,
               'permutation_seed':permutation_seed,'profiles':{k:v.tolist() for k,v in prof.items()}}

def prefix_summaries(trajectory,horizons,seed=0,method='',label=''):
    if trajectory.empty: raise ValueError('Empty trajectory')
    if 'row_kind' in trajectory and not trajectory.row_kind.eq('path').all():
        raise ValueError('Only single paths support horizon prefixes')
    out=[]
    for T in sorted(set(horizons)):
        if T<0: raise ValueError('Negative prefix horizon')
        summaries=[]
        for tid,rows in trajectory.groupby('target_id',sort=True):
            if int(rows.step.max())<T: raise ValueError('Trajectory shorter than requested prefix')
            part=rows[rows.step<=T]
            if part.step.duplicated().any() or set(part.step)!=set(range(T+1)):
                raise ValueError('Incomplete or duplicate path prefix')
            summaries.append({f'hit_{b}':int(part.loc[part.W<=float(b[1:]),'step'].min())
                               if (part.W<=float(b[1:])).any() else -1 for b in P.BANDS})
        out += P.band_rows_from_summaries(summaries,{'seed':seed,'method':method,'label':label,'eval_T':T})
    return pd.DataFrame(out)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['calibrate','profile','horizon']); ap.add_argument('--out-prefix',required=True)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--calibration-seed',type=int,default=8000)
    ap.add_argument('--calibration-targets',type=int,default=200); ap.add_argument('--calibration-bundle')
    ap.add_argument('--permutation-seed',type=int,default=8000); ap.add_argument('--profiles',default='base,sigma,equal,perm1,perm2,perm3')
    ap.add_argument('--horizons',default='30,60,120,240'); ap.add_argument('--eval-T',type=int,default=60)
    ap.add_argument('--method',choices=['random','greedy','value_fiedler','value_none','bc','scst'],default='greedy')
    ap.add_argument('--checkpoint'); ap.add_argument('--bank-dir'); ap.add_argument('--eval-targets',type=int,default=20)
    ap.add_argument('--K',type=int,default=6); ap.add_argument('--tag',default='r_mlj_s1_a4'); ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); P.set_oracle('dense'); P.setup_logging()
    if a.action=='calibrate':
        C.guard_smoke(a.calibration_seed,a.calibration_targets,0,a.smoke,a.tag)
        if not a.smoke and not 8000<=a.calibration_seed<=8999: raise ValueError('Calibration seed must be in 8000s')
        if C.preflight(a.out_prefix,'mlj_s1_calibration',vars(a)): return
        tm=P.Timer(); df,meta=calibrate(a.calibration_seed,a.calibration_targets,a.permutation_seed)
        file=Path(a.out_prefix+'_profiles.json'); P.atomic_write_text(file,json.dumps(meta,indent=2))
        C.write_artifacts(a.out_prefix,'mlj_s1_calibration',vars(a),{'calibration':df,'timing':pd.DataFrame([tm.read()])},
                          extra_files=[file],metadata=meta)
        return
    horizons=[int(x) for x in a.horizons.split(',')]
    T=max(horizons) if a.action=='horizon' else a.eval_T
    C.guard_smoke(a.seed,a.eval_targets,T,a.smoke,a.tag)
    entries=P.load_bank(a.seed,'eval',a.eval_targets,a.bank_dir)
    if a.action=='horizon':
        tables,meta=runner.evaluate(entries,a.method,T,a.K,'W',a.checkpoint,seed=a.seed)
        tables['prefix_bands']=prefix_summaries(tables['traj'],horizons,a.seed,a.method,meta['label'])
        C.write_artifacts(a.out_prefix,'mlj_s1_horizon',{**vars(a),'eval_bank':P.bank_digests(entries)},tables,
                          checkpoints=[a.checkpoint] if a.checkpoint else [],metadata=meta)
    else:
        if not a.calibration_bundle: raise ValueError('Profile sweep requires a calibration bundle')
        b=C.validate_bundle(a.calibration_bundle,'mlj_s1_calibration')
        files=[x for x in b['files'] if x.endswith('_profiles.json')]
        if len(files)!=1: raise ValueError('Missing unique profiles artifact')
        calibration=json.loads((Path(a.calibration_bundle).parent/files[0]).read_text())
        for name in a.profiles.split(','):
            if name not in calibration['profiles']: raise ValueError(f'Unknown profile {name}')
            prof=P.TolProfile(name,tuple(calibration['profiles'][name]))
            tables,meta=runner.evaluate(entries,a.method,T,a.K,'W',a.checkpoint,prof,a.seed)
            C.write_artifacts(a.out_prefix+'_'+name,'mlj_s1_profile_frozen',
                {**vars(a),'profile':name,'eval_bank':P.bank_digests(entries)},tables,
                extra_files=[a.calibration_bundle,Path(a.calibration_bundle).parent/files[0]],
                checkpoints=[a.checkpoint] if a.checkpoint else [],metadata=meta)

if __name__=='__main__': main()
