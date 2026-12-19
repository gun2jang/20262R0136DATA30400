#!/usr/bin/env python
"""Phase 15 exploratory test inference (user request 2026-12-19). NOT a change of the locked Phase 15 selection.

- Reuses notebook cells 1-4 (setup/guard, data, O0 CPU verification, GPU prep) from phase15_source.py unchanged,
  except OUT -> phase15_lab/full/explore_test_v1 (final_night_v1 is read only).
- No training. O1/O3 weights read from final_night_v1/checkpoints (SHA256 verified).
- Fusion specs = Phase 15 family_best from final_night_v1/selection.json (no new tuning).
- Scoring once per model: O3 test depth 30, O1 test depth 50 (O1+O3 uses O1[:, :30]); P14 from Phase 14 test cache.
- Order: O3 score -> O3, P14+O3 CSVs -> O1 score -> O1, P14+O1, O1+O3 CSVs.
"""
import os, sys, re, json, time
from pathlib import Path
assert 'torch' not in sys.modules
BDA = Path('<BDA>'); os.chdir(BDA)
src = (BDA / 'phase15' / 'phase15_source.py').read_text()
parts = re.split(r'^(# %%(?: \[md\])?)\n', src, flags=re.M)
cells = [parts[i + 1] for i in range(1, len(parts), 2) if parts[i] == '# %%']
old = "OUT=ROOT/'phase15_lab'/('smoke' if SMOKE else 'full')/RUN_TAG;CK=OUT/'checkpoints'"
assert cells[0].count(old) == 1 and cells[0].count('\nSMOKE=False\n') == 1
ROLE = os.environ.get('EXPLORE_ROLE', 'main'); assert ROLE in ('main', 'shard')
GPU = 8 if ROLE == 'main' else int(os.environ['EXPLORE_GPU'])   # user approved GPUs 5-8 (2026-12-19)
assert GPU in (5, 6, 7, 8) and (ROLE == 'main') == (GPU == 8)
OUTNAME = 'explore_test_v1' if ROLE == 'main' else f'explore_test_v1_gpu{GPU}'
cells[0] = cells[0].replace(old, f"OUT=ROOT/'phase15_lab'/'full'/'{OUTNAME}';CK=OUT/'checkpoints'")
assert cells[0].count('GPU_PHYSICAL=8;') == 1
cells[0] = cells[0].replace('GPU_PHYSICAL=8;', f'GPU_PHYSICAL={GPU};')
ns_role = {'ROLE': ROLE, 'GPUN': GPU}
assert cells[3].startswith('import torch')
ns = {'__name__': '__main__', **ns_role}
for i, c in enumerate(cells[:4], 1):
    print(f'[explore {time.strftime("%F %T")}] cell {i} start', flush=True)
    exec(compile(c, f'<phase15_source:code{i}>', 'exec'), ns)
exec(compile(r'''
FN=ROOT/'phase15_lab'/'full'/'final_night_v1'
assert not SMOKE and len(TE)==len(test_all)
SELJ=json.loads((FN/'selection.json').read_text());FB=SELJ['family_best']
assert SELJ['selected']['name']=='P14_incumbent' and SELJ['improved_over_p14'] is False
CKPT={}
for a in ('O1','O3'):
    sm=json.loads((FN/f'{a}_summary.json').read_text());p=FN/'checkpoints'/sm['file']
    h=sha_file(p);assert h==sm['sha256'],f'{a} checkpoint hash mismatch';CKPT[a]=(p,h)
event('explore_started',family_best={k:FB[k] for k in ('O3','P14+O3','O1','P14+O1','O1+O3')},checkpoints={k:v[1] for k,v in CKPT.items()})
PLAN=json.loads((ROOT/'phase15_lab'/'full'/'explore_test_v1'/'o1_shard_plan.json').read_text())
def shard_label(a,b):return f'O1_test_d50_rows{a}_{b}'
if ROLE=='shard':
    sh=[x for x in PLAN['shards'] if x['gpu']==GPUN];assert len(sh)==1;a,b=sh[0]['rows']
    get_scores(shard_label(a,b),*CKPT['O1'],[QTEST[i] for i in TE[a:b]],kT[a:b,:50].copy())
    resource_guard();event('explore_shard_done',gpu=GPUN,rows=[a,b],peaks=PEAK);raise SystemExit(0)
SUB=OUT/'submissions';SUB.mkdir(exist_ok=True)
ic=[f'item_id_{k}' for k in range(1,11)];P14_CSV_SHA=o0['p14_selected_csv_sha256']
S={'P14':X14s}
def predict(k2,l4idx,scores,s):return fuse(k2,l4idx,s['depth'],[(s['w'][n],scores[n]) for n in sorted(s['w'])])   # same as notebook O4 cell
def make(fam):
    s=FB[fam];d=s['depth'];assert all(S[n].shape[1]>=d for n in s['w']),fam
    final=predict(kT,lT,S,s);sub=submission_df(test,final)
    dst=SUB/fam.replace('+','_plus_');dst.mkdir(exist_ok=True);csvp=dst/f'{STUDENT_ID}_final.csv'
    assert csvp.resolve()!=P14_CSV.resolve();atomic_csv(csvp,sub)
    back=pd.read_csv(csvp,dtype=str)
    checks={'rows':len(back)==len(test),'columns':list(back.columns)==['query_id']+ic,'query_order':back.query_id.tolist()==[x['query_id'] for x in test],
            'query_unique':bool(back.query_id.is_unique),'no_missing':int(back.isna().sum().sum())==0,'items_in_catalog':bool(back[ic].isin(set(doc_ids)).all().all()),
            'items_unique_per_row':bool((back[ic].nunique(axis=1)==10).all()),'reread_equal':back.equals(sub)}
    reload={n:(X14s if n=='P14' else np.load(OUT/f'{n}_test_d{DEPTH[n]}_scores.npy')) for n in s['w']}
    checks['reproducible_from_saved_scores']=bool(np.array_equal(predict(kT,lT,reload,s),final))
    assert all(checks.values()),checks
    info={'family':fam,'spec':s,'csv':str(csvp),'sha256':sha_file(csvp),'checks':checks,
          'tune':next({'R@10':float(r['tune_R10']),'MRR@10':float(r['tune_MRR10'])} for r in TG if r['name']==s['name']),
          'holdout_posthoc':HO.get(s['name']),
          'top1_changed_vs_p14':float((final[:,0]!=inc_test[TE,0]).mean()),
          'top10_overlap_vs_p14':float(np.mean([len(set(a)&set(b)) for a,b in zip(final[:,:10],inc_test[TE,:10])])),
          'p14_csv_sha_unchanged':sha_file(P14_CSV)==P14_CSV_SHA}
    assert info['p14_csv_sha_unchanged'];RES[fam]=info;write_json('explore_submissions.json',RES)
    event('explore_csv_ready',**{k:info[k] for k in ('family','csv','sha256','top1_changed_vs_p14','top10_overlap_vs_p14')})
TG=pd.read_csv(FN/'O4_tune_grid.csv')[['name','tune_R10','tune_MRR10']].to_dict('records')
_hm=pd.read_csv(FN/'O4_metrics.csv');HO={r['spec']:{'R@10':float(r['R@10']),'MRR@10':float(r['MRR@10'])} for _,r in _hm[_hm.split=='holdout'].iterrows() if isinstance(r['spec'],str)}
RES={};DEPTH={'O3':30,'O1':50}
assert FB['O3']['depth']<=30 and FB['P14+O3']['depth']<=30 and FB['O1']['depth']<=50 and FB['P14+O1']['depth']<=30 and FB['O1+O3']['depth']<=30
S['O3']=get_scores('O3_test_d30',*CKPT['O3'],[QTEST[i] for i in TE],kT[:,:30].copy())
make('O3');make('P14+O3')
# O1 test: prefix rows [0,c) reused from the first GPU-7 run (label rows0_15400, committed part only); rest split over GPUs (o1_shard_plan.json)
pre=PLAN['prefix'];c=pre['rows'];W7=ROOT/'phase15_lab'/'full'/'explore_test_v1_gpu7'
st=json.loads((W7/f"{pre['label']}_progress.json").read_text());idp=kT[:pre['label_rows'],:50].copy()
assert st['identity']['model_sha']==CKPT['O1'][1] and st['identity']['idx_sha']==digest(idp) and st['committed']>=c*50
zp=np.load(W7/f"{pre['label']}_scores.npy")[:c].copy();assert zp.shape==(c,50) and np.isfinite(zp).all()
pieces=[zp];edge=c;last=0
for x in sorted(PLAN['shards'],key=lambda x:x['rows'][0]):
    a,b=x['rows'];assert a==edge;edge=b
    d_=ROOT/'phase15_lab'/'full'/f"explore_test_v1_gpu{x['gpu']}";lab=shard_label(a,b);pp=d_/f'{lab}_progress.json'
    ida=kT[a:b,:50].copy();wpid=ROOT/'logs'/f"phase15_explore_gpu{x['gpu']}.pid";event('explore_waiting_shard',gpu=x['gpu'],rows=[a,b])
    while True:
        st=json.loads(pp.read_text()) if pp.exists() else None
        if st and st['committed']==ida.size:break
        pid=int(wpid.read_text()) if wpid.exists() else None
        if pid is None or not Path(f'/proc/{pid}').exists():
            time.sleep(5);st=json.loads(pp.read_text()) if pp.exists() else None
            if st and st['committed']==ida.size:break
            raise RuntimeError(f"GPU {x['gpu']} shard not running and incomplete; relaunch launch_explore_shard.sh {x['gpu']}, then this")
        if time.monotonic()-last>600:event('explore_waiting_shard',gpu=x['gpu'],committed=st['committed'] if st else 0,total=ida.size);last=time.monotonic()
        resource_guard();time.sleep(30)
    assert st['identity']['model_sha']==CKPT['O1'][1] and st['identity']['idx_sha']==digest(ida)
    z_=np.load(d_/f'{lab}_scores.npy');assert z_.shape==ida.shape and np.isfinite(z_).all();pieces.append(z_)
assert edge==len(TE)
S['O1']=np.concatenate(pieces).astype(np.float32);assert S['O1'].shape==(len(TE),50)
atomic_npy(OUT/'O1_test_d50_scores.npy',S['O1']);event('explore_o1_merged',prefix_rows=c,shards=PLAN['shards'])
make('O1');make('P14+O1');make('O1+O3')
resource_guard();write_json('resource_peaks_final.json',PEAK)
event('explore_completed',n_csv=len(RES),peaks=PEAK)
print(json.dumps(RES,indent=1,default=str))
''', '<explore>', 'exec'), ns)
