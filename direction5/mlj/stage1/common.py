"""Stage 1 provenance and atomic, validated artifact bundles."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import pandas as pd
import numpy as np
from mlj import protocol as P

# Evaluation kinds have a schema independent of the supplied file map.
EVAL_KINDS = {'mlj_s1_b1', 'mlj_s1_matched', 'mlj_s1_value_retrained',
              'mlj_s1_profile_frozen', 'mlj_s1_profile_trained', 'mlj_s1_horizon',
              'mlj_s1_constructive_eval', 'mlj_s1_a2_eval', 'mlj_s1_beam'}

# Contracts must not be weakened by editing a manifest's self-declared file map.
SCHEMAS = {
    'mlj_s1_a2_train': ({'episodes','updates','timing'}, ('_data.pkl.gz',), 1, 1),
    'mlj_s1_witness': ({'strata','registry','summary','timing'}, ('_witness.json',), 0, 1),
    'mlj_s1_witness_rescore': ({'rescore','timing'}, (), 0, 1),
    'mlj_s1_constructive_population': ({'registry'}, (), 0, 1),
    'mlj_s1_calibration': ({'calibration','timing'}, ('_profiles.json',), 0, 1),
    'mlj_s1_state_bank': ({'candidates','sources','scores','regret','timing'}, ('_states.json',), 1, 2),
    'mlj_s1_analysis': ({'contrasts'}, (), 0, 2),
    'mlj_s1_cost_recovery': ({'quality','costs'}, (), 0, 2),
}

def contract(kind, tables, inputs, models, prefix):
    required, sidecars, nmodels, ninputs = SCHEMAS.get(kind, (set(), (), None, 0))
    if kind in EVAL_KINDS:
        required = {'bands','targets','timing','traj'}
    if kind == 'mlj_s1_horizon': required = required | {'prefix_bands'}
    if not required <= set(tables): raise ValueError('Missing required tables: '+str(required-set(tables)))
    if nmodels is not None and len(models)!=nmodels: raise ValueError('Required checkpoint count mismatch')
    if len(inputs)<ninputs: raise ValueError('Missing required input artifacts')
    for suffix in sidecars:
        if Path(str(prefix)+suffix).resolve() not in {Path(x).resolve() for x in inputs}:
            raise ValueError('Missing required sidecar: '+suffix)
    if kind=='mlj_s1_constructive_population' and not any(str(x).endswith('_population.json') for x in inputs):
        raise ValueError('Missing constructive population proof')
    if kind in ('mlj_s1_analysis','mlj_s1_cost_recovery','mlj_s1_state_bank') and not any(str(x).endswith('_bundle.json') for x in inputs):
        raise ValueError('Missing source bundle linkage')
    return required

class CommittedArtifactChanged(ValueError):
    """A committed model/input/sidecar of an existing bundle changed or vanished (S1-03). Never adopted by a retry:
    restore the trusted bytes or use a new output prefix. Only generated CSV tables and the manifest are regenerable."""


def check_committed(bp):
    """Refuse when an existing bundle's committed (non-generated) files changed or are missing."""
    bp=Path(bp)
    if not bp.exists(): return
    try:
        b=json.loads(bp.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise CommittedArtifactChanged(f'{bp.name}: unreadable committed bundle ({e}); restore it or use a new prefix')
    if not isinstance(b,dict) or not isinstance(b.get('files'),dict): return
    pre=str(bp)[:-len('_bundle.json')]
    manifest_name=b.get('manifest')
    tables=[]
    if manifest_name and (bp.parent/manifest_name).exists():
        try: tables=json.loads((bp.parent/manifest_name).read_text()).get('tables',[])
        except (OSError, json.JSONDecodeError): tables=[]
    generated={os.path.relpath(Path(pre+'_'+t+'.csv'),bp.parent) for t in tables}
    own=Path(pre).name+'_'
    for name,digest in b['files'].items():
        base=Path(name).name
        # Generated outputs of THIS request (tables, manifest, own output sidecars such as _witness.json/_states.json)
        # are regenerable. Committed = models (.pt), model-bound data (_data.pkl.gz) and external inputs.
        if name==manifest_name or name in generated or (base.startswith(own) and not base.endswith(('.pt','_data.pkl.gz'))):
            continue
        f=bp.parent/name
        if not f.exists():
            raise CommittedArtifactChanged(f'committed artifact missing: {name}; restore trusted bytes or use a new prefix')
        if P.file_sha256(f)!=digest:
            raise CommittedArtifactChanged(f'committed artifact changed: {name}; restore trusted bytes or use a new prefix')


def preflight(prefix, kind, config):
    """Reserve identity before sidecar writes; skip only a fully validated run.

    An interrupted matching request may regenerate its own artifacts. Unknown
    pre-reservation artifacts are refused, never adopted or deleted.
    """
    prefix=Path(prefix); bp=Path(str(prefix)+'_bundle.json'); rp=Path(str(prefix)+'_request.json')
    identity=fingerprint(kind=kind, config=config)
    if rp.exists():
        old=json.loads(rp.read_text())
        if old.get('fingerprint')!=identity: raise ValueError('Fingerprint conflict; choose a new output prefix')
    elif bp.exists():
        old=json.loads(bp.read_text()); mp=prefix.parent/old.get('manifest','')
        manifest=json.loads(mp.read_text())
        if fingerprint(kind=manifest['kind'],config=manifest['config'])!=identity or manifest.get('stage1_source')!=source_digest():
            raise ValueError('Fingerprint conflict; choose a new output prefix')
    elif any(prefix.parent.glob(prefix.name+'_*')):
        raise ValueError('Unowned partial artifacts: missing request identity')
    check_committed(bp)                       # S1-03: committed model/input changes are never adopted
    if bp.exists():
        try: validate_bundle(bp,kind)
        except (ValueError, OSError, KeyError, json.JSONDecodeError): pass
        else: return bp
    prefix.parent.mkdir(parents=True,exist_ok=True)
    P.atomic_write_text(rp,json.dumps({'kind':kind,'config':config,'fingerprint':identity,
                        'attempt_id':P.ATTEMPT_ID,'stage1_source':source_digest()},indent=2,default=str))
    return None

def source_digest():
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode()); h.update(b'\0'); h.update(p.read_bytes())
    return h.hexdigest()

def fingerprint(**parts):
    return P.fingerprint(stage1_source=source_digest(), code=P.code_version(), oracle_id=P.oracle_id(), **parts)

def write_artifacts(prefix, kind, config, tables, *, extra_files=(), checkpoints=(), metadata=None):
    """Stamp all tables; manifest and file hashes are committed before the bundle."""
    if not kind.startswith('mlj_s1_'): raise ValueError('Stage 1 kind required')
    contract(kind,tables,extra_files,checkpoints,prefix)
    prefix=Path(prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    bp=Path(str(prefix)+'_bundle.json'); mp=Path(str(prefix)+'_manifest.json')
    metadata=dict(metadata or {})
    models={os.path.relpath(Path(p), bp.parent):P.file_sha256(p) for p in checkpoints}
    inputs={os.path.relpath(Path(p), bp.parent):P.file_sha256(p) for p in extra_files}
    fp=fingerprint(kind=kind, config=config, models=models, inputs=inputs)
    rp=Path(str(prefix)+'_request.json'); identity=fingerprint(kind=kind,config=config)
    if rp.exists() and json.loads(rp.read_text()).get('fingerprint')!=identity:
        raise ValueError('Fingerprint conflict; choose a new output prefix')
    check_committed(bp)
    if bp.exists():
        old=json.loads(bp.read_text())
        old_path=bp.parent/old['manifest']
        if old_path.exists():
            old_manifest=json.loads(old_path.read_text())
            if old_manifest.get('config')!=json.loads(json.dumps(config,default=str)) or old.get('kind')!=kind:
                raise ValueError('Fingerprint conflict; choose a new output prefix')
        elif not rp.exists(): raise ValueError('Missing request identity for incomplete bundle')
        try: validate_bundle(bp,kind)
        except (ValueError,OSError,KeyError): pass
        else:
            if old.get('fingerprint')!=fp: raise ValueError('Fingerprint conflict; input artifacts changed')
            return bp
    P.atomic_write_text(rp,json.dumps({'kind':kind,'config':config,'fingerprint':identity,
                        'attempt_id':P.ATTEMPT_ID,'stage1_source':source_digest()},indent=2,default=str))
    manifest={'kind':kind,'config':config,'metadata':metadata,'fingerprint':fp,'attempt_id':P.ATTEMPT_ID,
              'stage1_source':source_digest(),'CODE_VERSION':P.code_version(),'ORACLE_ID':P.oracle_id(),
              'tables':sorted(tables),'models':models,'inputs':inputs}
    files=[]
    for suffix,table in tables.items():
        if not suffix.replace('_','').isalnum(): raise ValueError('Invalid table suffix')
        p=Path(str(prefix)+'_'+suffix+'.csv')
        df=pd.DataFrame(table).copy()
        df['CODE_VERSION']=P.code_version(); df['ORACLE_ID']=P.oracle_id(); df['stage1_source']=source_digest()
        P.atomic_to_csv(P.stamp(df,fp),p); files.append(p)
    P.atomic_write_text(mp,json.dumps(manifest,indent=2,default=str))
    files += [mp]+[Path(p) for p in extra_files]+[Path(p) for p in checkpoints]
    req=P.rel_names(bp,files)
    P.write_bundle(bp,fp,files,{'stage1_source':source_digest(),'required_files':req,
                   'models':models,'model_id':next(iter(models.values())) if len(models)==1 else '',
                   **metadata},kind=kind,manifest=mp)
    validate_bundle(bp)
    return bp

def validate_bundle(path, expected_kind=None, _seen=None):
    """Refuse incomplete, unstamped, changed-model or foreign-provenance inputs. Linked source bundles (inputs ending
    in _bundle.json) are validated RECURSIVELY with a cycle guard (S1-04); the Stage-1 manifest fingerprint is
    RECOMPUTED from kind/config/models/inputs and kind/attempt/code/oracle are cross-checked (S1-08)."""
    path=Path(path); key=path.resolve()
    _seen=set() if _seen is None else _seen
    if key in _seen: raise ValueError(f'cyclic bundle linkage: {path}')
    _seen=_seen|{key}
    status,b=P.bundle_status(path,kind=expected_kind)
    if status!='complete': raise ValueError(f'{path}: {status}')
    mf=b.get('manifest')
    if not mf or mf not in b['files']: raise ValueError('Missing linked manifest')
    manifest=json.loads((path.parent/mf).read_text())
    if not b.get('fingerprint') or not b.get('attempt_id'): raise ValueError('Missing run identity')
    if manifest.get('fingerprint') != b['fingerprint']: raise ValueError('Manifest fingerprint mismatch')
    if b.get('CODE_VERSION')!=P.code_version() or b.get('ORACLE_ID')!=P.oracle_id():
        raise ValueError('Code/oracle provenance mismatch')
    if b['kind'].startswith('mlj_s1_'):
        for field in ('kind','attempt_id','CODE_VERSION','ORACLE_ID'):
            if manifest.get(field)!=b.get(field): raise ValueError(f'Manifest/bundle {field} mismatch')
        recomputed=fingerprint(kind=manifest['kind'],config=manifest.get('config'),models=manifest.get('models',{}),
                               inputs=manifest.get('inputs',{}))
        if recomputed!=b['fingerprint']: raise ValueError('Manifest fingerprint does not recompute (resealed manifest?)')
    for name in (manifest.get('inputs',{}) if b['kind'].startswith('mlj_s1_') else {}):
        if name.endswith('_bundle.json'):
            validate_bundle(path.parent/name, None, _seen)       # S1-04: transitive source validation
    pre=Path(str(path)[:-len('_bundle.json')])
    if b['kind'].startswith('mlj_s1_'):
        if b.get('stage1_source')!=source_digest() or manifest.get('stage1_source')!=source_digest():
            raise ValueError('Stage 1 source mismatch')
        schema=contract(b['kind'],manifest.get('tables',[]),[path.parent/x for x in manifest.get('inputs',{})],manifest.get('models',{}),pre)
        required=[Path(str(pre)+'_'+s+'.csv') for s in set(manifest.get('tables',[]))|schema]
        if not required: raise ValueError('Missing table schema')
        if b['kind'] in EVAL_KINDS:
            required += [Path(str(pre)+'_'+s+'.csv') for s in ('bands','targets','timing','traj')]
        for name,digest in manifest.get('inputs',{}).items():
            if b['files'].get(name)!=digest: raise ValueError('Input linkage mismatch')
        required += [path.parent/x for x in manifest.get('inputs',{})]
        models=manifest.get('models',{})
        if models!=b.get('models',{}): raise ValueError('Model linkage mismatch')
        method=manifest.get('metadata',{}).get('method',manifest.get('config',{}).get('method'))
        if b['kind'] in EVAL_KINDS and method in ('bc','dagger','scst','ppo','reinforce','value_none','value_fiedler'):
            if len(models)!=1 or b.get('model_id')!=next(iter(models.values()),None):
                raise ValueError('Learned evaluation requires selected checkpoint model_id')
        if b['kind'] in EVAL_KINDS and method=='beam':
            required.append(Path(str(pre)+'_beamnodes.csv'))
        for name,mid in models.items():
            if name not in b['files'] or b['files'][name]!=mid: raise ValueError('Checkpoint model_id mismatch')
        required += [path.parent/x for x in models]
    else:
        ckpts=[path.parent/n for n in b['files'] if n.endswith('.pt')]
        data=next((path.parent/n for n in b['files'] if n.endswith('_data.pkl.gz')),None)
        required=P.required_files(b['kind'],pre,data=data,beam='beam' in b.get('label',''),ckpt=ckpts[0] if ckpts else None,
                                  ckpts=ckpts)
        if b.get('model_id') and (len(ckpts)!=1 or P.file_sha256(ckpts[0])!=b['model_id']):
            raise ValueError('Checkpoint model_id mismatch')
        if b['kind']=='mlj_uni' and any(b.get('label','').startswith(m) for m in
                ('bc','dagger','scst','ppo','reinforce','value_')) and not ckpts:
            raise ValueError('Missing learned checkpoint')
    for name in P.rel_names(path,required):
        if name not in b['files']: raise ValueError(f'Required artifact missing: {name}')
    generated={os.path.relpath(Path(str(pre)+'_'+s+'.csv'),path.parent) for s in manifest.get('tables',[])}
    for name in b['files']:
        if name.endswith('.csv') and (not b['kind'].startswith('mlj_s1_') or name in generated):
            frame=pd.read_csv(path.parent/name)
            if not {'fingerprint','attempt_id'}<=set(frame.columns): raise ValueError('Unstamped CSV')
            if not frame.empty and (not frame.fingerprint.eq(b['fingerprint']).all() or
                                   not frame.attempt_id.eq(b['attempt_id']).all()):
                raise ValueError('CSV identity mismatch')
    if b['kind'] in EVAL_KINDS and manifest.get('models'):
        timing=pd.read_csv(str(pre)+'_timing.csv')
        ck=P.torch_load(path.parent/next(iter(manifest['models'])))
        phases={'train_original':'train_cost'}
        if 'train_bank_build_cost' in ck: phases['warm_train']='train_bank_build_cost'
        elif (timing.phase=='warm_train').any(): raise ValueError('Unbacked training bank cost')
        for phase,field in phases.items():
            original=timing[timing.phase==phase]
            if len(original)!=1: raise ValueError('Missing unique '+phase+' cost')
            for cost in ('wall_s','cpu_s','oracle_calls'):
                observed=float(original.iloc[0][cost+'_method_total']); expected=float(ck[field][cost])
                matches=(observed==expected) if cost=='oracle_calls' else np.isclose(observed,expected,rtol=1e-12,atol=1e-9)
                if not np.isfinite([observed,expected]).all() or not matches:
                    raise ValueError(phase+' cost differs from checkpoint')
    return b

def guard_smoke(seed, targets, horizon, smoke=False, tag=''):
    if smoke and (not 9000<=seed<=9999 or targets>3 or horizon>10 or not tag.startswith('r_mlj_s1_smoke')):
        raise ValueError('Smoke requires seed 9000..9999, <=3 targets, T<=10, r_mlj_s1_smoke tag')
