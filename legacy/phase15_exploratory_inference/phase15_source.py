# %% [md]
# DATA304 Phase 15 — 최종 야간 실험: Large 추가학습 · model-aware hard-negative mining · 앙상블
#
# **출발점 (Phase 14, 검증됨)**: DeBERTa-v3-large epoch 2 (`large_ep2.pt`), 선정 방법 = depth 30, L4 prior 0.35 + Large 0.65.
# Tune R@10 0.800 / Holdout R@10 0.797333 / Kaggle public 0.81689. 목표: public 0.85에 최대한 접근.
#
# **가설**
# - H1 (O1): 같은 fit 그룹으로 낮은 LR(5e-6) 1 epoch 추가학습을 하면 ep2보다 tune R@10이 오른다 (아직 수렴 전이었다는 가정; ep1→ep2에서 0.783→0.798).
# - H2 (O3): ep2가 실제로 헷갈리는 상품(model-aware hard negative)으로 그룹을 바꾸면, 같은 학습량에서 O1보다 더 오른다.
# - H3 (O4): 서로 다른 데이터로 학습한 모델(P14, O1, O3)의 점수 앙상블이 단일 모델보다 낫다.
#
# **실행 순서**: Ch0 설정·데이터 → O0 기존 결과 검증 → O2 hard-negative mining (ep2만 필요하므로 O1보다 먼저 실행해 실패를 일찍 발견) → O1 추가학습 → O3 신규 그룹 학습 → O4 tune grid로 선정 고정 → holdout 평가 → O5 test (tune R@10이 P14보다 오를 때만).
#
# **규칙**: fit/tune/holdout 분할은 Phase 14와 같음. 선정은 tune R@10, 동률 시 MRR@10, 그다음 더 싼 방법. 선정을 고정한 뒤에만 holdout을 계산·평가함. Holdout과 public leaderboard로 설정을 바꾸지 않음. Kaggle 자동 제출 없음.
#
# **자원 제한**: 물리 GPU 8만 사용 (UUID masking), VRAM ≤ 21 GiB, CPU thread 4, 프로세스 RSS ≤ 24 GiB (20 GiB 경고), 호스트 가용 RAM 시작 시 ≥ 50 GiB · 실행 중 ≥ 25 GiB, 호스트 디스크 여유 ≥ 45 GiB (2026-12-18 사용자 지정), Phase 15 신규 디스크 ≤ 20 GiB, GPU 85 °C.

# %%
# Ch0-1 — 설정, GPU 8 UUID masking (torch import 전), 자원 guard
from pathlib import Path
import os, sys, time, json, hashlib, zipfile, io, shutil, random, re, html, math, gc, fcntl, subprocess
ROOT=Path.cwd().resolve()
DATA=ROOT/'project_release.zip';BUNDLE=ROOT/'Phase14_inputs.zip'
P14=ROOT/'phase14_lab'/'full'/'large_comparative_v1'
assert DATA.is_file() and BUNDLE.is_file() and P14.is_dir(),'Run from bda/ with Phase 14 outputs present.'
SMOKE=False
RUN_TEST=os.environ.get('PHASE15_RUN_TEST','1')=='1'
GPU_PHYSICAL=8;CPU_THREADS=4;SEED=42;STUDENT_ID='YOUR_STUDENT_ID'
SCORE_DEPTH=50;GROUP_WIDTH=8;EFFECTIVE_GROUPS=8;MICRO_GROUPS=1;LARGE_INFER_BATCH=16
LR_NEW=5e-6;EPOCHS_NEW=1;HARD_LAMBDA=.30;WARMUP_FRAC=.06
SAVE_EVERY=2 if SMOKE else 250
INFER_COMMIT=512 if SMOKE else 16384
MINE_K=16;MINE_POOL=64;MINE_CHUNK=512
HIGH_N=3;MID_N=2;OLD_HARD_COLS=(5,6)          # fit_groups negative_5/6 = role ce_hard (weight 2.0)
W_OLD_HARD=2.0;W_HIGH=2.0;W_MID=1.25           # mined weights follow ce_hard (2.0) / dense (1.25) roles
LIM={'vram_gib':21.0,'rss_warn_gib':20.0,'rss_stop_gib':24.0,'ram_start_gib':50.0,'ram_run_gib':25.0,
     'host_disk_gib':45.0,'phase_disk_gib':20.0,'gpu_temp_c':85}
RESUME_GIB=5.6;FINAL_GIB=1.8
INTERRUPT_AT=int(os.environ.get('PHASE15_SMOKE_INTERRUPT_AT','0')) if SMOKE else 0
RUN_TAG='final_night_v1'
OUT=ROOT/'phase15_lab'/('smoke' if SMOKE else 'full')/RUN_TAG;CK=OUT/'checkpoints'
OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True)
assert 'torch' not in sys.modules,'Fresh process required before GPU masking.'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]=str(CPU_THREADS)
os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HOME']=str(ROOT/'phase14_hf');os.environ['HF_HUB_OFFLINE']='1'   # reuse Phase 14 pretrained cache, no download
os.environ['MPLBACKEND']='Agg'
T0=time.monotonic()
def nvs(fields):
    return subprocess.check_output(['nvidia-smi','-i',str(GPU_PHYSICAL),'--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).strip()
def gpu_snapshot():
    r=[x.strip() for x in nvs('index,uuid,name,memory.total,memory.used,memory.free,temperature.gpu').split(',')]
    assert len(r)==7 and int(r[0])==GPU_PHYSICAL
    return {'index':int(r[0]),'uuid':r[1],'name':r[2],'total_mib':int(r[3]),'used_mib':int(r[4]),'free_mib':int(r[5]),'temp':int(r[6])}
def gpu_others():
    s=subprocess.check_output(['nvidia-smi','-i',str(GPU_PHYSICAL),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    return [int(x.strip()) for x in s.splitlines() if x.strip().isdigit() and int(x.strip())!=os.getpid()]
def available_ram_gib():
    with open('/proc/meminfo') as f:
        for l in f:
            if l.startswith('MemAvailable:'):return int(l.split()[1])/2**20
    raise RuntimeError('MemAvailable missing')
def tree_rss_gib():
    pids=[os.getpid()];seen=set();tot=0
    while pids:
        p=pids.pop()
        if p in seen:continue
        seen.add(p)
        try:
            with open(f'/proc/{p}/status') as f:
                for l in f:
                    if l.startswith('VmRSS:'):tot+=int(l.split()[1])
            with open(f'/proc/{p}/task/{p}/children') as f:pids+=[int(x) for x in f.read().split()]
        except OSError:pass
    return tot/2**20
def dir_gib(p):
    return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())/2**30
PEAK={'rss_gib':0.,'vram_reserved_gib':0.,'gpu_used_mib':0,'gpu_temp_c':0,'phase_disk_gib':0.,'min_host_free_gib':1e9,'min_ram_avail_gib':1e9}
def resource_guard(start=False):
    free=shutil.disk_usage(ROOT).free/2**30;ram=available_ram_gib();rss=tree_rss_gib();pdisk=dir_gib(OUT)
    PEAK.update(rss_gib=max(PEAK['rss_gib'],rss),phase_disk_gib=max(PEAK['phase_disk_gib'],pdisk),
                min_host_free_gib=min(PEAK['min_host_free_gib'],free),min_ram_avail_gib=min(PEAK['min_ram_avail_gib'],ram))
    if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
        PEAK['vram_reserved_gib']=max(PEAK['vram_reserved_gib'],sys.modules['torch'].cuda.max_memory_reserved()/2**30)
    g=gpu_snapshot();PEAK['gpu_used_mib']=max(PEAK['gpu_used_mib'],g['used_mib']);PEAK['gpu_temp_c']=max(PEAK['gpu_temp_c'],g['temp'])
    tmp=OUT/'resource_peaks.json.tmp';tmp.write_text(json.dumps(PEAK,indent=2));tmp.replace(OUT/'resource_peaks.json')
    assert free>=LIM['host_disk_gib'],f'Host disk free {free:.1f} GiB < {LIM["host_disk_gib"]}'
    assert pdisk<=LIM['phase_disk_gib'],f'Phase 15 disk {pdisk:.1f} GiB > {LIM["phase_disk_gib"]}'
    assert ram>=(LIM['ram_start_gib'] if start else LIM['ram_run_gib']),f'Host MemAvailable {ram:.1f} GiB too low'
    assert rss<=LIM['rss_stop_gib'],f'Process RSS {rss:.1f} GiB > {LIM["rss_stop_gib"]}'
    if rss>=LIM['rss_warn_gib']:print(f'WARNING: process RSS {rss:.1f} GiB >= {LIM["rss_warn_gib"]}',flush=True)
    assert g['uuid']==GPU_UUID
    assert not gpu_others(),f'Other compute process on GPU 8: {gpu_others()}'
    assert g['temp']<LIM['gpu_temp_c'],f"GPU8 temperature {g['temp']}C"
    if start:assert g['free_mib']>=LIM['vram_gib']*1024,f"GPU8 free {g['free_mib']} MiB"
    else:assert g['used_mib']<=LIM['vram_gib']*1024,f"GPU8 used {g['used_mib']} MiB > {LIM['vram_gib']} GiB"
    return free
g=gpu_snapshot();GPU_UUID=g['uuid']
assert '4090' in g['name'] and g['total_mib']>=23500,g
inherited=os.environ.get('CUDA_VISIBLE_DEVICES')
assert inherited in (None,'',str(GPU_PHYSICAL),GPU_UUID),f'Existing CUDA mask {inherited!r}'
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=GPU_UUID
print('Physical GPU 8:',g,'-> logical cuda:0')
if '_lock' in globals():_lock.close()
_lock=(OUT/'run.lock').open('a+')
try:fcntl.flock(_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise RuntimeError('Another process is writing to this run.')
resource_guard(start=True)
print('ROOT',ROOT,'OUT',OUT,'SMOKE',SMOKE,'RUN_TEST',RUN_TEST,'LIM',LIM)

# %%
# Ch0-2 — 데이터, Phase 14와 같은 분할·후보·지표 (Phase 14 코드와 동일한 정의)
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from scipy.stats import binomtest
from collections import Counter
from tqdm.auto import tqdm
def now():return (time.monotonic()-T0)/60
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def digest(a):return sha_bytes(np.ascontiguousarray(a).tobytes())
def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(p)
def write_json(n,obj):atomic_json(OUT/n,obj)
def atomic_csv(p,df):
    tmp=p.with_suffix(p.suffix+'.tmp');df.to_csv(tmp,index=False);tmp.replace(p)
def atomic_npy(p,a):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,a,allow_pickle=False)
    tmp.replace(p)
def event(stage,**kw):
    r={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'stage':stage,'elapsed_minutes':round(now(),2),**kw}
    with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(r,default=str)+'\n')
    write_json('status.json',r);print(r,flush=True)
def read_source(name):
    with zipfile.ZipFile(DATA) as z:
        names=[n for n in z.namelist() if Path(n).name==name and not n.startswith('__MACOSX/')]
        assert len(names)==1;return z.read(names[0])
with zipfile.ZipFile(BUNDLE) as z:
    bm=json.loads(z.read('bundle_manifest.json'))
    assert bm['version']=='phase14_inputs_v1'
    for n,h in bm['files'].items():assert sha_bytes(z.read(n))==h,n
def bread(n):
    with zipfile.ZipFile(BUNDLE) as z:return z.read(n)
def barray(n):return np.load(io.BytesIO(bread(n)),allow_pickle=False)
def clean(x):
    if x is None:return ''
    if isinstance(x,list):x=' '.join(str(t) for t in x)
    return ' '.join(re.sub(r'<[^>]+>',' ',html.unescape(str(x))).split())
raw={n:read_source(n+'.json') for n in ('catalog','train_gold','test_queries')}
hashes={n:sha_bytes(b) for n,b in raw.items()};assert hashes==bm['data']
catalog=sorted(json.loads(raw['catalog']),key=lambda x:x['item_id'])
train=json.loads(raw['train_gold']);test_all=json.loads(raw['test_queries']);del raw
assert (len(catalog),len(train),len(test_all))==(50000,20000,19858)
doc_ids=np.array([x['item_id'] for x in catalog]);item_idx={s:i for i,s in enumerate(doc_ids)}
f,v=train_test_split(np.arange(len(train)),test_size=.2,random_state=SEED);f,v=np.sort(f),np.sort(v)
fit_all=[train[i] for i in f];val_all=[train[i] for i in v];fit_docs=np.array([item_idx[x['item_id']] for x in fit_all],np.int32)
tune_pos=np.sort(np.random.default_rng(SEED).choice(len(val_all),1000,replace=False));hold_pos=np.setdiff1d(np.arange(4000),tune_pos)
split=pd.DataFrame({'query_id':[x['query_id'] for x in train],'split':'fit'});split.loc[v,'split']='validation'
tuning=pd.DataFrame({'query_id':[val_all[i]['query_id'] for i in np.r_[tune_pos,hold_pos]],'split':['tune']*1000+['holdout']*3000})
for df_,n in ((split,'split_seed42.csv'),(tuning,'tuning_split.csv')):
    pd.testing.assert_frame_equal(df_.sort_values('query_id').reset_index(drop=True),pd.read_csv(io.BytesIO(bread(n)),dtype=str).sort_values('query_id').reset_index(drop=True))
tune_set=set(tuning.query_id[tuning.split=='tune'])
def load_idxs(n,rows):
    with barray(n) as a:
        x=a['indices'].copy()
        assert np.array_equal(a['query_ids'],[r['query_id'] for r in rows]) and np.array_equal(a['catalog_ids'],doc_ids)
    assert x.shape==(len(rows),200) and x.dtype==np.int32
    return x
KV=load_idxs('K2_depth100_validation_top200.npz',val_all);KT=load_idxs('K2_test_top200.npz',test_all)
LV=load_idxs('L4_evidence_mix_validation_top200.npz',val_all);LT=load_idxs('selected_test_top200.npz',test_all)
assert digest(KV)==bm['val_base_sha'] and digest(KT)==bm['test_base_sha']
ZLV=barray('L2_full_validation_scores.npy');ZAV=barray('L1_val_scores.npy')
ZLT20=barray('selected_L2_evidence_test_d20_scores.npy');ZAT20=barray('selected_L4_lex_test_scores.npy')
def zscore(a):
    a=np.asarray(a,np.float64);return (a-a.mean(1,keepdims=True))/np.maximum(a.std(1,keepdims=True),1e-8)
def br(n,d):return np.broadcast_to(1/(10+np.arange(1,d+1,dtype=np.float64)),(n,d))
def reorder(base,score):
    d=score.shape[1];assert score.shape[0]==len(base) and np.isfinite(score).all()
    return np.concatenate([np.take_along_axis(base[:,:d],np.argsort(-score,axis=1,kind='stable'),1),base[:,d:]],axis=1)
def l4(base,zl,za):
    return reorder(base,.45*zscore(br(len(base),20))+.45*zscore(zl[:,:20])+.1*zscore(za[:,:20]))
assert np.array_equal(l4(KV,ZLV,ZAV),LV) and np.array_equal(l4(KT,ZLT20,ZAT20),LT)
def submission_df(rows,idx):
    df_=pd.DataFrame(doc_ids[idx[:,:10]],columns=[f'item_id_{i}' for i in range(1,11)])
    df_.insert(0,'query_id',[x['query_id'] for x in rows]);return df_
def ranks(rows,idx):
    gold=np.array([item_idx[x['item_id']] for x in rows]);m=idx==gold[:,None];return np.where(m.any(1),m.argmax(1)+1,0)
def metrics(r):
    return {**{f'R@{i}':float(((r>0)&(r<=i)).mean()) for i in (1,5,10,20,30,50)},
             'MRR@10':float(np.divide(1.,r,out=np.zeros(len(r)),where=(r>0)&(r<=10)).mean())}
def key(rows,idx):
    m=metrics(ranks(rows,idx));return m['R@10'],m['MRR@10']
def align_prior(k2,l4idx,d):
    a=k2[:,:d];b=l4idx[:,:d];o=np.argsort(a,axis=1,kind='stable');sa=np.take_along_axis(a,o,1)
    bo=np.argsort(b,axis=1,kind='stable');sb=np.take_along_axis(b,bo,1);assert np.array_equal(sa,sb)
    inv=np.empty_like(o);np.put_along_axis(inv,o,bo+1,axis=1)
    return 1/(10+inv.astype(np.float64))
def fuse(k2,l4idx,d,parts):
    # Phase 14 normalization: z = (1 - sum w) * zscore(L4 prior) + sum_i w_i * zscore(model_i[:, :d])
    p=zscore(align_prior(k2,l4idx,d));z=(1-sum(w for w,_ in parts))*p
    for w,s in parts:z=z+w*zscore(s[:,:d])
    return reorder(k2,z)
val=val_all
tuneix=np.flatnonzero([x['query_id'] in tune_set for x in val]);holdix=np.setdiff1d(np.arange(len(val)),tuneix)
gdf=pd.read_csv(io.BytesIO(bread('fit_groups.csv')),dtype={'query_id':str}).set_index('query_id')
gdf=gdf.loc[[x['query_id'] for x in fit_all]]
G_full=np.array([[item_idx[str(x)] for x in row] for row in gdf[['positive_id']+[f'negative_{i}' for i in range(1,8)]].to_numpy()],np.int32)
W_full=gdf[[f'weight_{i}' for i in range(1,8)]].to_numpy(np.float32)
ROLES=gdf[[f'role_{i}' for i in range(1,8)]].to_numpy()
assert np.array_equal(G_full[:,0],fit_docs) and (ROLES[:,4]=='ce_hard').all() and (ROLES[:,5]=='ce_hard').all()
print('data ready',len(fit_all),len(tuneix),len(holdix),len(test_all))

# %% [md]
# ## O0 — Phase 14 결과 검증 (읽기만 함, Phase 14 파일은 수정하지 않음)
# 체크포인트·토큰 캐시 SHA256, 분할, 후보 순서, 캐시 점수의 identity, incumbent 순위와 제출 CSV를 캐시 점수만으로 정확히 재현하는지 확인한다. GPU 재채점 확인은 GPU 준비 후 실행한다.

# %%
P14_EP2=P14/'checkpoints'/'large_ep2.pt'
p14done=json.loads((P14/'large_done.json').read_text());assert p14done['best']['epoch']==2
EP2_SHA=p14done['best']['sha256']
o0={'large_ep2_sha256':sha_file(P14_EP2)};assert o0['large_ep2_sha256']==EP2_SHA,'large_ep2.pt hash mismatch'
for n in ('large_tokens','large_test_tokens'):
    meta=json.loads((P14/f'{n}.json').read_text());o0[f'{n}_sha256']=sha_file(P14/f'{n}.npz');assert o0[f'{n}_sha256']==meta['sha256'],n
psel=json.loads((P14/'selection.json').read_text())
assert psel['parent']=={'kind':'fusion','depth':30,'attr':0.0,'large':0.65} and psel['compare_alpha']==0.0
T14=np.load(P14/'large_ep2_tune_scores.npy');H14=np.load(P14/'N2_large_holdout_scores.npy');X14=np.load(P14/'selected_large_test_scores.npy')
assert T14.shape==(len(tuneix),50) and H14.shape==(len(holdix),50) and X14.shape==(len(test_all),30)
for pfile,idx in (('large_ep2_tune_progress.json',KV[tuneix,:50].copy()),('N2_large_holdout_progress.json',KV[holdix,:50].copy()),('selected_large_test_progress.json',KT[:,:30].copy())):
    st=json.loads((P14/pfile).read_text());assert st['identity']['idx_sha']==digest(idx) and st['identity']['model_sha']==EP2_SHA and st['committed']==idx.size,pfile
INC={'name':'P14_incumbent','family':'P14','depth':30,'w':{'P14':.65}}
inc_t=fuse(KV[tuneix],LV[tuneix],30,[(.65,T14)]);inc_h=fuse(KV[holdix],LV[holdix],30,[(.65,H14)])
with np.load(P14/'N4_selected_validation_top200.npz') as r:
    assert np.array_equal(r['indices'][tuneix],inc_t) and np.array_equal(r['indices'][holdix],inc_h)
o0['tune_key']=key([val[i] for i in tuneix],inc_t);o0['holdout_key']=key([val[i] for i in holdix],inc_h)
assert abs(o0['tune_key'][0]-psel['tune'][0])<1e-12 and abs(o0['tune_key'][1]-psel['tune'][1])<1e-12
inc_test=fuse(KT,LT,30,[(.65,X14)])
with np.load(P14/'selected_test_top200.npz') as r:assert np.array_equal(r['indices'],inc_test)
P14_CSV=P14/'selected'/f'{STUDENT_ID}_final.csv'
pd.testing.assert_frame_equal(submission_df(test_all,inc_test),pd.read_csv(P14_CSV,dtype=str))
o0['p14_selected_csv']=str(P14_CSV);o0['p14_selected_csv_sha256']=sha_file(P14_CSV)
manifest={'version':RUN_TAG,'smoke':SMOKE,'data':hashes,'bundle_sha':sha_file(BUNDLE),'p14_ep2_sha':EP2_SHA,
          'p14_tokens_sha':o0['large_tokens_sha256'],'seed':SEED,'lr':LR_NEW,'epochs':EPOCHS_NEW,'effective_groups':EFFECTIVE_GROUPS,
          'micro_groups':MICRO_GROUPS,'group_width':GROUP_WIDTH,'pair_lambda':HARD_LAMBDA,'warmup':WARMUP_FRAC,'score_depth':SCORE_DEPTH,
          'mining':{'k':MINE_K,'pool':MINE_POOL,'high':HIGH_N,'mid':MID_N,'old_hard_cols':OLD_HARD_COLS,'weights':[W_OLD_HARD,W_HIGH,W_MID],'version':'tfidf_word12_char35_v1'},
          'gpu_uuid':GPU_UUID}
if (OUT/'manifest.json').exists():assert json.loads((OUT/'manifest.json').read_text())==json.loads(json.dumps(manifest)),'Configuration changed; use a new RUN_TAG.'
else:write_json('manifest.json',manifest)
MANIFEST_SHA=sha_file(OUT/'manifest.json')
# Smoke subsets (full run uses everything)
if SMOKE:TP=np.arange(16);HP=np.arange(16);TE=np.arange(8);N=64
else:TP=np.arange(len(tuneix));HP=np.arange(len(holdix));TE=np.arange(len(test_all));N=len(fit_all)
tix=tuneix[TP];hix=holdix[HP]
tr=[val[i] for i in tix];hr=[val[i] for i in hix];test=[test_all[i] for i in TE];fit=fit_all[:N]
kt,lt,kh,lh,kT,lT=KV[tix],LV[tix],KV[hix],LV[hix],KT[TE],LT[TE]
T14s,H14s,X14s=T14[TP],H14[HP],X14[TE]
G=G_full[:N].copy();W=W_full[:N].copy()
write_json('O0_verification.json',o0)
event('O0_cpu_verified',**o0)

# %% [md]
# ## GPU 준비 — Phase 14 환경·캐시 재사용
# torch는 여기서 처음 import한다 (GPU 8 UUID mask 이후). Pretrained cache(`phase14_hf`)와 Phase 14 토큰 캐시를 읽기만 하고 복제하지 않는다. VRAM은 allocator fraction으로 21 GiB 미만(context 포함)으로 묶는다.

# %%
import torch
from torch.nn import functional as TF
from transformers import AutoTokenizer,AutoModelForSequenceClassification,AutoConfig,get_linear_schedule_with_warmup
from huggingface_hub import snapshot_download
from importlib.metadata import version
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and '4090' in torch.cuda.get_device_name(0)
torch.cuda.set_device(0);DEVICE='cuda:0'
assert str(torch.cuda.get_device_properties(0).uuid)==GPU_UUID.removeprefix('GPU-'),'cuda:0 is not physical GPU 8'
torch.set_num_threads(CPU_THREADS);torch.backends.cuda.matmul.allow_tf32=True
TOTAL_GIB=torch.cuda.get_device_properties(0).total_memory/2**30
torch.cuda.set_per_process_memory_fraction(min(1.,(LIM['vram_gib']-0.75)/TOTAL_GIB),0)   # 0.75 GiB left for CUDA context
env={'torch':torch.__version__,'transformers':version('transformers'),'cuda':torch.version.cuda,'gpu':GPU_UUID}
p14env=json.loads((P14/'gpu_environment.json').read_text());env['same_as_phase14']=p14env=={k:env[k] for k in p14env}
write_json('gpu_environment.json',env);print(env)
src=json.loads((P14/'large_source.json').read_text())
MODEL_PATH=Path(snapshot_download(src['model'],revision=src['commit'],local_files_only=True,allow_patterns=['config.json','model.safetensors','spm.model','tokenizer_config.json','tokenizer.json','special_tokens_map.json']))
tok=AutoTokenizer.from_pretrained(MODEL_PATH,trust_remote_code=False,use_fast=False,local_files_only=True)
def ragged_decode(flat,off,n):
    assert off.shape==(n+1,) and off[0]==0 and off[-1]==len(flat)
    return [flat[off[i]:off[i+1]].tolist() for i in range(n)]
with np.load(P14/'large_tokens.npz',allow_pickle=False) as r:
    DOCS=ragged_decode(r['doc_flat'],r['doc_off'],len(catalog));QFIT=ragged_decode(r['fit_flat'],r['fit_off'],len(fit_all));QVAL=ragged_decode(r['val_flat'],r['val_off'],len(val))
with np.load(P14/'large_test_tokens.npz',allow_pickle=False) as r:QTEST=ragged_decode(r['flat'],r['off'],len(test_all))
def seed_all(seed=SEED):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def release():
    gc.collect();torch.cuda.empty_cache()
def state_cpu(m):return {k:v.detach().cpu() for k,v in m.state_dict().items()}
def checked_save(p,obj,est_gib):
    free=shutil.disk_usage(ROOT).free/2**30;pd_=dir_gib(OUT)
    assert free-est_gib>=LIM['host_disk_gib'],f'Not saving {p.name}: host free {free:.1f} GiB - {est_gib} < {LIM["host_disk_gib"]}'
    assert pd_+est_gib<=LIM['phase_disk_gib'],f'Not saving {p.name}: phase disk {pd_:.1f}+{est_gib} > {LIM["phase_disk_gib"]}'
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)
def model_init(checkpoint,training=False):
    seed_all()
    cfg=AutoConfig.from_pretrained(MODEL_PATH,num_labels=1,trust_remote_code=False,local_files_only=True)
    m=AutoModelForSequenceClassification.from_config(cfg,trust_remote_code=False)
    sd=torch.load(checkpoint,map_location='cpu',weights_only=True);m.load_state_dict(sd,strict=True);del sd
    if training:m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return m.to(DEVICE)
def build_batch(qs,ds):
    pairs=[]
    for q,d in zip(qs,ds):
        a=[tok.cls_token_id]+list(q)+[tok.sep_token_id]+DOCS[int(d)]+[tok.sep_token_id]
        assert len(a)<=512;pairs.append((a,len(q)+2))
    length=min(512,8*math.ceil(max(len(a) for a,_ in pairs)/8))
    ids=np.full((len(pairs),length),tok.pad_token_id,np.int64);mask=np.zeros_like(ids);tt=np.zeros_like(ids)
    for i,(a,s) in enumerate(pairs):ids[i,:len(a)]=a;mask[i,:len(a)]=1;tt[i,s:len(a)]=1
    return {k:torch.as_tensor(v,device=DEVICE) for k,v in [('input_ids',ids),('attention_mask',mask),('token_type_ids',tt)]}
def forward(m,qs,ds):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=m(**build_batch(qs,ds)).logits.reshape(-1)
    return z.float()
def large_objective(z,weights):
    loss=TF.cross_entropy(z,torch.zeros(len(z),dtype=torch.long,device=DEVICE))
    weights=weights/weights.sum(1,keepdim=True)
    return loss+HARD_LAMBDA*(weights*TF.softplus(z[:,1:]-z[:,:1])).sum(1).mean()
def score_progress(label):
    mp=OUT/f'{label}_progress.json'
    return json.loads(mp.read_text()) if mp.exists() else None
def score(m,queries,idx,label,model_sha):
    # Resumable chunked inference (Phase 14 design): memmap output + committed position.
    assert len(queries)==len(idx) and idx.ndim==2
    batch=LARGE_INFER_BATCH
    ident={'model_sha':model_sha,'idx_sha':digest(idx),'shape':list(idx.shape),'batch':batch,'manifest':MANIFEST_SHA}
    p=OUT/f'{label}_scores.npy';mp=OUT/f'{label}_progress.json';total=idx.size;w=idx.shape[1]
    if mp.exists():
        st=json.loads(mp.read_text());assert st['identity']==ident and p.is_file();pos=st['committed']
        out=np.lib.format.open_memmap(p,mode='r+');assert out.shape==idx.shape
    else:
        out=np.lib.format.open_memmap(p,mode='w+',dtype=np.float32,shape=idx.shape);pos=0
        out.flush();atomic_json(mp,{'identity':ident,'committed':0})
    if pos<total:
        assert m is not None
        m.eval();start=time.monotonic();origin=pos;committed=pos;flat=idx.ravel()
        with torch.inference_mode():
            for j in tqdm(range(pos,total,batch),desc=label,mininterval=30):
                e=min(j+batch,total);qn=np.arange(j,e)//w
                a=forward(m,[queries[i] for i in qn],flat[j:e]).cpu().numpy();assert np.isfinite(a).all();out.ravel()[j:e]=a
                if e-committed>=INFER_COMMIT or e==total:
                    out.flush()
                    with p.open('rb') as fd:os.fsync(fd.fileno())
                    atomic_json(mp,{'identity':ident,'committed':e});committed=e
                    rate=(e-origin)/max(time.monotonic()-start,1e-6)
                    event('inference_progress',split=label,pairs=e,total=total,pairs_per_sec=round(rate,1),eta_minutes=round((total-e)/max(rate,1e-6)/60,1))
                    resource_guard()
    z=np.asarray(out).copy();del out;assert np.isfinite(z).all();return z
def get_scores(label,ckpt,sha,queries,idx):
    st=score_progress(label)
    if st is not None and st['committed']==idx.size:return score(None,queries,idx,label,sha)
    m=model_init(ckpt);z=score(m,queries,idx,label,sha);del m;release();return z
resource_guard()
event('gpu_ready',model=str(MODEL_PATH),vram_fraction_gib=LIM['vram_gib']-0.75)

# %% [md]
# ### O0 (계속) — GPU 재채점으로 ep2 출력 재현 확인
# Phase 14 tune 채점과 같은 배치 구성(앞 512 pairs, batch 16)으로 다시 채점해 캐시 점수와 비교한다. bf16 autocast라 비트 단위 일치는 기대하지 않고 허용오차 0.05로 본다.

# %%
m=model_init(P14_EP2)
n=512;flat=KV[tuneix,:50].ravel()[:n];qn=np.arange(n)//50;zz=[]
m.eval()
with torch.inference_mode():
    for j in range(0,n,LARGE_INFER_BATCH):
        zz.append(forward(m,[QVAL[tuneix[i]] for i in qn[j:j+LARGE_INFER_BATCH]],flat[j:j+LARGE_INFER_BATCH]).cpu().numpy())
zz=np.concatenate(zz);diff=np.abs(zz-T14.ravel()[:n])
o0.update(gpu_rescore_pairs=n,gpu_rescore_max_abs_diff=float(diff.max()),gpu_rescore_mean_abs_diff=float(diff.mean()),
          gpu_rescore_top1_agree=float(np.mean(zz[:(n//50)*50].reshape(-1,50).argmax(1)==T14[:n//50].argmax(1))))
assert diff.max()<0.05,f'ep2 re-score differs from Phase 14 cache: {diff.max()}'
write_json('O0_verification.json',o0);del m;release();resource_guard()
event('O0_gpu_verified',max_abs_diff=o0['gpu_rescore_max_abs_diff'],mean_abs_diff=o0['gpu_rescore_mean_abs_diff'])

# %% [md]
# ## O2 — Model-aware hard-negative mining (fit query · fit 상품만 사용)
# 1. 후보 풀 = fit positive 상품 16,000개 (기존 fit negative도 모두 이 안에 있음). tune/holdout/test 데이터는 쓰지 않는다.
# 2. Sparse retrieval: word TF-IDF (1–2 gram, 상품 전체 텍스트)와 char_wb TF-IDF (3–5 gram, title+store+features 앞부분)의 cosine을 0.5:0.5로 섞는다. Query 512개씩 chunk로 계산하고 dense 전체 행렬은 만들지 않는다.
# 3. 제외: positive, 기존 negative 7개, positive와 정규화 title이 같은 상품(중복 상품 가능성). 남은 상위 16개 = 신규 후보.
# 4. `large_ep2.pt`로 (positive + 후보 16개)를 채점한다. 후보를 점수순으로 정렬해 상위 3개 = 고득점 negative, 나머지 13개의 가운데 2개 = 중간 난이도 negative.
# 5. 신규 그룹 = [positive, 기존 ce_hard 2개, 고득점 3개, 중간 2개]. 가중치 2.0×5 (ce_hard와 같음), 1.25×2 (dense와 같음). 후보가 부족하면 기존 negative(same_leaf→dense→lower 순)로 결정론적으로 채우고 비율을 기록한다.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
FIELDS=('title','store','features','description')
def norm_title(x):return re.sub(r'[^a-z0-9]+',' ',clean(x.get('title')).lower()).strip()
def leaf(x):
    cp=x.get('category_path')
    if isinstance(cp,list):return str(cp[-1]) if cp else ''
    return str(cp or '').split('>')[-1].strip()
mine_c=OUT/'O2_candidates.npz';mine_m=OUT/'O2_candidates.json'
mident={'manifest':MANIFEST_SHA,'N':N,'groups':digest(G)}
if mine_m.exists():
    mi=json.loads(mine_m.read_text());assert mi['identity']==mident and mi['sha256']==sha_file(mine_c)
    with np.load(mine_c) as r:CAND=r['cand'].copy();CSIM=r['sim'].copy()
    mstats=mi['stats']
else:
    event('O2_retrieval_start')
    POOL=np.unique(fit_docs);pos_in_pool={int(d):i for i,d in enumerate(POOL)}
    dw_text=[' '.join(clean(catalog[int(i)].get(k)) for k in FIELDS)[:20000] for i in POOL]
    dc_text=[' '.join(clean(catalog[int(i)].get(k)) for k in ('title','store','features'))[:1500] for i in POOL]
    wv=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.5,sublinear_tf=True,max_features=400000,dtype=np.float32,token_pattern=r'(?u)\b\w+\b')
    cv=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_df=.5,sublinear_tf=True,max_features=400000,dtype=np.float32)
    DW=wv.fit_transform(dw_text).T.tocsr();del dw_text;DC=cv.fit_transform(dc_text).T.tocsr();del dc_text
    event('O2_tfidf_fitted',word_vocab=DW.shape[0],char_vocab=DC.shape[0],word_nnz=int(DW.nnz),char_nnz=int(DC.nnz),rss_gib=round(tree_rss_gib(),2))
    TITLE=[norm_title(catalog[int(i)]) for i in POOL];BY_TITLE={}
    for k_,t_ in enumerate(TITLE):
        if t_:BY_TITLE.setdefault(t_,[]).append(k_)
    CAND=np.full((N,MINE_K),-1,np.int32);CSIM=np.full((N,MINE_K),np.nan,np.float32)
    n_title_dup=0;n_short=0
    for s in tqdm(range(0,N,MINE_CHUNK),desc='O2 retrieval',mininterval=30):
        rows=fit[s:s+MINE_CHUNK]
        qw=[' '.join(clean(r['text']) for r in x['reviews']) for x in rows]
        S=0.5*(wv.transform(qw)@DW).toarray()+0.5*(cv.transform([q[:4000] for q in qw])@DC).toarray()
        for j in range(len(rows)):
            i=s+j;bad=[pos_in_pool[int(d)] for d in G[i]]
            dup=np.array(BY_TITLE.get(TITLE[pos_in_pool[int(G[i,0])]],[]),dtype=np.int64)
            n_title_dup+=len(set(dup.tolist())-set(bad));S[j,bad]=-np.inf;S[j,dup]=-np.inf
            top=np.argpartition(-S[j],MINE_POOL)[:MINE_POOL];top=top[np.argsort(-S[j,top],kind='stable')]
            top=top[np.isfinite(S[j,top])][:MINE_K]
            if len(top)<MINE_K:n_short+=1
            CAND[i,:len(top)]=POOL[top];CSIM[i,:len(top)]=S[j,top]
        del S
        resource_guard()
    del DW,DC,wv,cv;gc.collect()
    mstats={'pool_size':int(len(POOL)),'title_duplicates_excluded':int(n_title_dup),'queries_with_short_candidates':int(n_short),
            'mean_sim_rank1':float(np.nanmean(CSIM[:,0])),'mean_sim_rank16':float(np.nanmean(CSIM[:,-1]))}
    with (mine_c.with_suffix('.tmp')).open('wb') as fh:np.savez_compressed(fh,cand=CAND,sim=CSIM)
    mine_c.with_suffix('.tmp').replace(mine_c);atomic_json(mine_m,{'identity':mident,'sha256':sha_file(mine_c),'stats':mstats})
event('O2_retrieval_done',**mstats)
assert np.all((CAND>=0).sum(1)>=0)
# Model scoring of [positive, 16 candidates] with Phase 14 ep2 (missing candidate slots point to the positive and are masked)
valid=CAND>=0
IDX2=np.concatenate([G[:,:1],np.where(valid,CAND,G[:,:1])],axis=1).astype(np.int32)
Z2=get_scores('O2_mine',P14_EP2,EP2_SHA,[QFIT[i] for i in range(N)],IDX2)
zpos=Z2[:,0];zc=np.where(valid,Z2[:,1:],-np.inf)
order_=np.argsort(-zc,axis=1,kind='stable');ranked=np.take_along_axis(CAND,order_,1);rz=np.take_along_axis(zc,order_,1)
G2=np.zeros((N,GROUP_WIDTH),np.int32);W2=np.zeros((N,GROUP_WIDTH-1),np.float32);R2=np.empty((N,GROUP_WIDTH-1),object)
fill_used=0;fill_rows=0
for i in range(N):
    nv=int(valid[i].sum());cand=[int(x) for x in ranked[i,:nv]]
    high=cand[:HIGH_N];rest=cand[HIGH_N:]
    mid=rest[max(0,len(rest)//2-MID_N//2):][:MID_N] if rest else []
    row=[int(G[i,0]),int(G[i,OLD_HARD_COLS[0]]),int(G[i,OLD_HARD_COLS[1]])];wr=[W_OLD_HARD,W_OLD_HARD];rr_=['ce_hard','ce_hard']
    for x in high:
        if x not in row:row.append(x);wr.append(W_HIGH);rr_.append('mined_high')
    for x in mid:
        if x not in row:row.append(x);wr.append(W_MID);rr_.append('mined_mid')
    if len(row)<GROUP_WIDTH:
        fill_rows+=1
        for c in (1,2,3,4,7):                     # same_leaf, same_leaf, dense, dense, lower
            if len(row)==GROUP_WIDTH:break
            x=int(G[i,c])
            if x not in row:row.append(x);wr.append(float(W[i,c-1]));rr_.append('fill_'+str(ROLES[i,c-1]));fill_used+=1
    assert len(row)==GROUP_WIDTH
    G2[i]=row;W2[i]=wr;R2[i]=rr_
assert np.array_equal(G2[:,0],G[:,0]) and np.all(np.diff(np.sort(G2,axis=1),axis=1)>0) and np.isin(G2,fit_docs).all() and (W2>0).all()
hi_mask=R2=='mined_high';mid_mask=R2=='mined_mid'
zsel=np.full((N,GROUP_WIDTH-1),np.nan);zmap=[dict(zip(IDX2[i].tolist(),Z2[i].tolist())) for i in range(N)]
for i in range(N):
    for c in range(GROUP_WIDTH-1):
        if R2[i,c].startswith('mined'):zsel[i,c]=zmap[i][int(G2[i,c+1])]
pos_leaf=np.array([leaf(catalog[int(d)]) for d in G2[:,0]],dtype=object)
same_leaf=np.array([[leaf(catalog[int(d)])==pos_leaf[i] for d in G2[i,1:]] for i in range(N)])
gstats={**mstats,'N':int(N),'fill_rows':int(fill_rows),'fill_rows_ratio':fill_rows/N,'fill_negatives':int(fill_used),'fill_negative_ratio':fill_used/(N*(GROUP_WIDTH-1)),
        'mined_high_per_query':float(hi_mask.sum()/N),'mined_mid_per_query':float(mid_mask.sum()/N),
        'ep2_score_positive_mean':float(zpos.mean()),'ep2_score_high_mean':float(np.nanmean(np.where(hi_mask,zsel,np.nan))),
        'ep2_score_mid_mean':float(np.nanmean(np.where(mid_mask,zsel,np.nan))),
        'high_above_positive_ratio':float(np.nansum(np.where(hi_mask,zsel>zpos[:,None],False))/max(1,hi_mask.sum())),
        'queries_any_candidate_above_positive':float(np.mean((zc>zpos[:,None]).any(1))),
        'positive_rank_among_17':float(np.mean(1+(zc>zpos[:,None]).sum(1))),
        'same_leaf_ratio_old_ce_hard':float(same_leaf[:,:2].mean()),'same_leaf_ratio_high':float(same_leaf[hi_mask].mean()) if hi_mask.any() else None,
        'same_leaf_ratio_mid':float(same_leaf[mid_mask].mean()) if mid_mask.any() else None,
        'new_vs_old_negative_overlap':0.0}
gtab=pd.DataFrame({'query_id':[x['query_id'] for x in fit],'positive_id':doc_ids[G2[:,0]]})
for c in range(GROUP_WIDTH-1):gtab[f'negative_{c+1}']=doc_ids[G2[:,c+1]];gtab[f'role_{c+1}']=R2[:,c];gtab[f'weight_{c+1}']=W2[:,c]
atomic_csv(OUT/'O2_fit_groups.csv',gtab);write_json('O2_group_stats.json',gstats)
print(pd.Series(gstats).to_string())
event('O2_groups_ready',**{k:gstats[k] for k in ('fill_rows_ratio','high_above_positive_ratio','positive_rank_among_17','same_leaf_ratio_high')})

# %% [md]
# ## O1 — 기존 fit 그룹으로 추가학습 (`large_ep2.pt`에서 시작)
# Phase 14와 같은 그룹·objective (listwise softmax + λ=0.30 weighted pairwise softplus), effective batch 8 groups, 2000 updates, LR 5e-6, 새 AdamW와 linear warmup(6 %) scheduler. Resume checkpoint는 250 updates마다 원자적으로 갱신하고, 끝나면 최종 가중치 1개만 남긴다.

# %%
def train_arm(name,groups,weights,init_ckpt,init_sha):
    steps=math.ceil(N/EFFECTIVE_GROUPS)
    ident={'manifest':MANIFEST_SHA,'arm':name,'init_sha':init_sha,'groups':digest(groups),'weights':digest(weights),'lr':LR_NEW,
           'epochs':EPOCHS_NEW,'steps':steps,'lambda':HARD_LAMBDA,'warmup':WARMUP_FRAC}
    done=OUT/f'{name}_done.json';final=CK/f'{name}_final.pt';resume=CK/f'{name}_resume.pt'
    if done.exists():
        info=json.loads(done.read_text());assert info['identity']==ident and sha_file(final)==info['sha256'],f'{name} done record mismatch'
        if resume.exists():resume.unlink()
        return info
    m=model_init(init_ckpt,training=True)
    opt=torch.optim.AdamW(m.parameters(),lr=LR_NEW,weight_decay=.01,foreach=False)
    sch=get_linear_schedule_with_warmup(opt,max(1,int(WARMUP_FRAC*steps)),steps)
    updates=0;losses=[];train_sec=0.
    if resume.exists():
        st=torch.load(resume,map_location='cpu',weights_only=True);assert st['identity']==ident
        m.load_state_dict(st['model'],strict=True);opt.load_state_dict(st['optimizer']);sch.load_state_dict(st['scheduler'])
        updates,losses,train_sec=st['updates'],st['losses'],st['train_seconds']
        torch.set_rng_state(st['cpu_rng']);torch.cuda.set_rng_state_all(st['cuda_rng']);del st;release()
        event('training_resuming',arm=name,updates=updates,total=steps)
    else:seed_all(SEED+1)
    order=np.random.default_rng(SEED+1).permutation(N)
    def persist(sec):
        checked_save(resume,{'identity':ident,'model':state_cpu(m),'optimizer':opt.state_dict(),'scheduler':sch.state_dict(),'updates':updates,
                             'losses':losses,'train_seconds':sec,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},RESUME_GIB)
    m.train();opt.zero_grad(set_to_none=True);start=time.monotonic();origin=updates
    for offset in tqdm(range(updates*EFFECTIVE_GROUPS,N,EFFECTIVE_GROUPS),desc=f'{name} train',mininterval=30):
        block=order[offset:offset+EFFECTIVE_GROUPS]
        for j in range(0,len(block),MICRO_GROUPS):
            b=block[j:j+MICRO_GROUPS]
            z=forward(m,[QFIT[int(i)] for i in b for _ in range(GROUP_WIDTH)],groups[b].ravel()).reshape(len(b),GROUP_WIDTH)
            loss=large_objective(z,torch.as_tensor(weights[b],device=DEVICE))
            assert torch.isfinite(loss),'non-finite loss';(loss*len(b)/len(block)).backward();losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sch.step();opt.zero_grad(set_to_none=True);updates+=1
        if updates==1 or updates%SAVE_EVERY==0 or updates==steps:
            sec=time.monotonic()-start;rate=(updates-origin)/max(sec,1e-6)
            event('training_progress',arm=name,updates=updates,total=steps,loss=round(float(np.mean(losses[-SAVE_EVERY*EFFECTIVE_GROUPS:])),5),
                  lr=sch.get_last_lr()[0],sec_per_update=round(1/max(rate,1e-9),3),remaining_minutes=round((steps-updates)/max(rate,1e-9)/60,1),
                  vram_peak_gib=round(torch.cuda.max_memory_reserved()/2**30,2))
            persist(train_sec+sec);release();resource_guard()
            if INTERRUPT_AT and updates>=INTERRUPT_AT and name=='O1' and not (OUT/'O1_smoke_interrupted.flag').exists():
                (OUT/'O1_smoke_interrupted.flag').touch();event('smoke_interrupt',arm=name,updates=updates)
                raise SystemExit(f'SMOKE: deliberate interrupt after persisting update {updates} (resume test)')
    assert updates==steps
    seconds=train_sec+(time.monotonic()-start if origin<steps else 0.)
    checked_save(final,state_cpu(m),FINAL_GIB);fsha=sha_file(final)
    per=EFFECTIVE_GROUPS//MICRO_GROUPS;blk=max(1,min(50,steps))
    curve=[[min(steps,(k+1)*blk),float(np.mean(losses[k*blk*per:(k+1)*blk*per]))] for k in range(math.ceil(steps/blk))]
    info={'identity':ident,'arm':name,'file':final.name,'sha256':fsha,'train_seconds':seconds,'updates':updates,
          'loss_mean':float(np.mean(losses)),'loss_first50':curve[0][1],'loss_last50':curve[-1][1],'curve':curve}
    del m,opt,sch;release()
    atomic_json(done,info)
    if resume.exists() and sha_file(final)==fsha:resume.unlink()   # keep only the verified final weights
    event('training_done',arm=name,sha256=fsha,train_minutes=round(seconds/60,1),loss_mean=info['loss_mean'])
    return info
def fixed_eval(z,k2,l4idx,rows):
    # Phase 14 per-epoch tune check: .45 prior + .55 model at depth 50
    return key(rows,reorder(k2,.45*zscore(align_prior(k2,l4idx,SCORE_DEPTH))+.55*zscore(z)))
O1=train_arm('O1',G,W,P14_EP2,EP2_SHA)
O1t=get_scores('O1_tune',CK/O1['file'],O1['sha256'],[QVAL[i] for i in tix],kt[:,:SCORE_DEPTH].copy())
O1['tune_fixed_eval']=fixed_eval(O1t,kt,lt,tr);write_json('O1_summary.json',{k:v for k,v in O1.items() if k!='identity'})
event('O1_completed',tune_fixed_eval=O1['tune_fixed_eval'],p14_fixed_eval=fixed_eval(T14s,kt,lt,tr))

# %% [md]
# ## O3 — 신규 hard-negative 그룹 학습 (원본 `large_ep2.pt`에서 독립적으로 시작)
# O1과 같은 LR·objective·effective batch·update 수·데이터 순서(seed). 다른 것은 negative 그룹(O2)뿐이다.

# %%
O3=train_arm('O3',G2,W2,P14_EP2,EP2_SHA)
O3t=get_scores('O3_tune',CK/O3['file'],O3['sha256'],[QVAL[i] for i in tix],kt[:,:SCORE_DEPTH].copy())
O3['tune_fixed_eval']=fixed_eval(O3t,kt,lt,tr);write_json('O3_summary.json',{k:v for k,v in O3.items() if k!='identity'})
event('O3_completed',tune_fixed_eval=O3['tune_fixed_eval'])

# %% [md]
# ## O4 — Tune grid로 선정을 고정한 뒤 holdout 평가
# 정규화는 Phase 14와 같다 (L4 prior와 각 모델 점수를 query별 z-score). 사전 정의한 grid:
# - 단일 신규 모델 (O1, O3): depth {20, 30, 50} × 모델 가중치 {0.35, 0.50, 0.65, 0.80}
# - 앙상블 (P14+O1, P14+O3, O1+O3): depth {20, 30} × 모델 가중치 합 {0.50, 0.65, 0.80} × 첫 모델 비중 {1/3, 1/2, 2/3}
# - Phase 14 incumbent (depth 30, 0.65)
#
# 선정: tune R@10 → MRR@10 → 비용(incumbent < 단일 < 앙상블, 얕은 depth). 선정 결과의 tune R@10이 incumbent보다 **높을 때만** 개선으로 보고 test를 실행한다. `selection.json`을 쓴 뒤에 holdout을 채점한다.

# %%
SPECS=[INC]
for a in ('O1','O3'):
    for d in (20,30,50):
        for b in (.35,.5,.65,.8):SPECS.append({'name':f'{a}_d{d}_w{b}','family':a,'depth':d,'w':{a:b}})
for a,c in (('P14','O1'),('P14','O3'),('O1','O3')):
    for d in (20,30):
        for B in (.5,.65,.8):
            for s in (1/3,1/2,2/3):
                wa,wc=round(B*s,4),round(B-round(B*s,4),4)
                SPECS.append({'name':f'{a}+{c}_d{d}_{wa}+{wc}','family':f'{a}+{c}','depth':d,'w':{a:wa,c:wc}})
def predict(k2,l4idx,scores,s):return fuse(k2,l4idx,s['depth'],[(s['w'][n],scores[n]) for n in sorted(s['w'])])
def cost(s):return (0,0) if s['name']=='P14_incumbent' else (len(s['w']),s['depth'])
TUNE={'P14':T14s,'O1':O1t,'O3':O3t}
grid=[]
for s in SPECS:
    r=ranks(tr,predict(kt,lt,TUNE,s));mm=metrics(r);grid.append({'name':s['name'],'family':s['family'],'depth':s['depth'],'w':json.dumps(s['w']),'tune_R10':mm['R@10'],'tune_MRR10':mm['MRR@10'],'tune_R1':mm['R@1']})
atomic_csv(OUT/'O4_tune_grid.csv',pd.DataFrame(grid))
def selkey(i):return (grid[i]['tune_R10'],grid[i]['tune_MRR10'],tuple(-x for x in cost(SPECS[i])))
best_i=max(range(len(SPECS)),key=selkey);inc_key=(grid[0]['tune_R10'],grid[0]['tune_MRR10'])
improved=grid[best_i]['tune_R10']>grid[0]['tune_R10']
fam_best={fam:SPECS[max((i for i,s in enumerate(SPECS) if s['family']==fam),key=selkey)] for fam in dict.fromkeys(s['family'] for s in SPECS)}
selection={'selected':SPECS[best_i] if improved else INC,'improved_over_p14':improved,'best_overall':SPECS[best_i],
           'best_overall_tune':[grid[best_i]['tune_R10'],grid[best_i]['tune_MRR10']],'incumbent_tune':list(inc_key),
           'family_best':fam_best,'grid_size':len(SPECS),
           'criterion':'tune R@10, then MRR@10, then cheaper (incumbent<single<ensemble, shallower); test only if tune R@10 strictly improves; holdout not used'}
if (OUT/'selection.json').exists():assert json.loads((OUT/'selection.json').read_text())==json.loads(json.dumps(selection)),'Selection changed on rerun'
else:write_json('selection.json',selection)
event('selection_locked',selected=selection['selected']['name'],improved=improved,tune=selection['best_overall_tune'],incumbent=list(inc_key))
print(pd.DataFrame(grid).sort_values(['tune_R10','tune_MRR10'],ascending=False).head(15).to_string(index=False))

# %%
# Holdout: scored only after selection.json is locked
O1h=get_scores('O1_holdout',CK/O1['file'],O1['sha256'],[QVAL[i] for i in hix],kh[:,:SCORE_DEPTH].copy())
O3h=get_scores('O3_holdout',CK/O3['file'],O3['sha256'],[QVAL[i] for i in hix],kh[:,:SCORE_DEPTH].copy())
HOLD={'P14':H14s,'O1':O1h,'O3':O3h}
methods={'L4':None,'P14_incumbent':INC,**{f'best_{fam}':s for fam,s in fam_best.items() if fam!='P14'},'SELECTED':selection['selected']}
gold_t=np.array([item_idx[x['item_id']] for x in tr]);gold_h=np.array([item_idx[x['item_id']] for x in hr])
def gold_rank(k2,gold):m_=k2==gold[:,None];return np.where(m_.any(1),m_.argmax(1)+1,0)
gk_t,gk_h=gold_rank(kt,gold_t),gold_rank(kh,gold_h)
rows_m=[];paired=[];perq={'query_id':[x['query_id'] for x in hr],'gold_K2_rank':gk_h};errs=[]
R={}
for nme,s in methods.items():
    rt=ranks(tr,lt if s is None else predict(kt,lt,TUNE,s));rh=ranks(hr,lh if s is None else predict(kh,lh,HOLD,s));R[nme]=(rt,rh)
    for sp,r in (('tune',rt),('holdout',rh)):rows_m.append({'method':nme,'split':sp,'spec':None if s is None else s['name'],**metrics(r)})
    perq[nme]=rh
for nme,(rt,rh) in R.items():
    for base in ('L4','P14_incumbent'):
        for sp,r,b in (('tune',rt,R[base][0]),('holdout',rh,R[base][1])):
            hit=(r>0)&(r<=10);bh=(b>0)&(b<=10);a=int((~bh&hit).sum());c=int((bh&~hit).sum())
            paired.append({'method':nme,'vs':base,'split':sp,'recovered':a,'regressed':c,'net':a-c,'delta_R10':(a-c)/len(r),'paired_p':binomtest(a,a+c,.5).pvalue if a+c else 1.})
    miss=(rh==0)|(rh>10);d=methods[nme]['depth'] if methods[nme] else 20
    errs.append({'method':nme,'holdout_misses':int(miss.sum()),'gold_outside_K2_top_depth':int((miss&((gk_h==0)|(gk_h>d))).sum()),
                 'gold_inside_depth_misranked':int((miss&(gk_h>0)&(gk_h<=d)).sum()),'depth':d})
dfm=pd.DataFrame(rows_m);dfp=pd.DataFrame(paired);dfe=pd.DataFrame(errs)
atomic_csv(OUT/'O4_metrics.csv',dfm);atomic_csv(OUT/'O4_paired.csv',dfp);atomic_csv(OUT/'O4_error_breakdown.csv',dfe);atomic_csv(OUT/'O4_holdout_per_query_ranks.csv',pd.DataFrame(perq))
# Query-level recovery vs Phase 14 incumbent on holdout (which queries the selected/best models fix or break)
rc=[]
for nme in methods:
    if nme in ('L4','P14_incumbent'):continue
    r=R[nme][1];b=R['P14_incumbent'][1];hit=(r>0)&(r<=10);bh=(b>0)&(b<=10)
    for typ,mask in (('recovered',~bh&hit),('regressed',bh&~hit)):
        for i in np.flatnonzero(mask):rc.append({'method':nme,'type':typ,'query_id':hr[i]['query_id'],'gold_K2_rank':int(gk_h[i]),'p14_rank':int(b[i]),'new_rank':int(r[i])})
atomic_csv(OUT/'O4_recovery_vs_p14.csv',pd.DataFrame(rc,columns=['method','type','query_id','gold_K2_rank','p14_rank','new_rank']))
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4))
for info,col in ((O1,'#2a6fdb'),(O3,'#d9622b')):
    c=np.array(info['curve']);ax.plot(c[:,0],c[:,1],label=info['arm'],color=col)
ax.set(xlabel='optimizer update',ylabel='train loss (mean per block)',title='Phase 15 training curves (from large_ep2)');ax.legend();fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=150);plt.close(fig)
hh=dfm[dfm.split=='holdout'].reset_index(drop=True)
fig,ax=plt.subplots(figsize=(9,4));ax.barh(hh.method,hh['R@10'],color=['#168658' if n=='SELECTED' else '#8396aa' for n in hh.method])
ax.bar_label(ax.containers[0],fmt='%.4f',padding=3);ax.set_xlim(max(0,hh['R@10'].min()-.03),min(1,hh['R@10'].max()+.03));ax.set_xlabel('Holdout R@10 (truncated axis)');fig.tight_layout();fig.savefig(OUT/'holdout_r10.png',dpi=150);plt.close(fig)
gt=pd.DataFrame(grid).sort_values(['tune_R10','tune_MRR10'],ascending=False).head(15)
fig,ax=plt.subplots(figsize=(9,5));ax.barh(gt.name[::-1],gt.tune_R10[::-1],color='#2a6fdb');ax.axvline(grid[0]['tune_R10'],color='k',ls='--',lw=1,label='P14 incumbent')
ax.set_xlim(gt.tune_R10.min()-.01,gt.tune_R10.max()+.005);ax.set_xlabel('Tune R@10');ax.legend();fig.tight_layout();fig.savefig(OUT/'tune_grid_top15.png',dpi=150);plt.close(fig)
pp=dfp[(dfp.vs=='P14_incumbent')&(dfp.split=='holdout')&(~dfp.method.isin(['P14_incumbent']))]
fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(pp));ax.bar(x-.2,pp.recovered,.4,label='recovered',color='#168658');ax.bar(x+.2,pp.regressed,.4,label='regressed',color='#c0392b')
ax.set_xticks(x,pp.method,rotation=30,ha='right');ax.set_ylabel('holdout queries vs P14 (R@10)');ax.legend();fig.tight_layout();fig.savefig(OUT/'holdout_paired_vs_p14.png',dpi=150);plt.close(fig)
print(dfm.round(4).to_string(index=False));print(dfp[dfp.vs=='P14_incumbent'].round(4).to_string(index=False));print(dfe.to_string(index=False))
event('O4_holdout_evaluated',selected=selection['selected']['name'],holdout=metrics(R['SELECTED'][1]),p14_holdout=metrics(R['P14_incumbent'][1]))

# %% [md]
# ## O5 — Test inference (tune R@10이 Phase 14보다 오른 경우에만)
# 선정된 spec에 쓰인 모델만 test를 채점한다. P14 점수는 Phase 14 test 캐시(depth 30)를 재사용한다. 개선이 없으면 Phase 14 제출 파일을 그대로 둔다. Smoke에서는 경로 검증을 위해 최고 비-incumbent spec으로 8개 query만 실행한다.

# %%
CKPT={'O1':(CK/O1['file'],O1['sha256']),'O3':(CK/O3['file'],O3['sha256'])}
sel=selection['selected'];forced=False
if SMOKE and not selection['improved_over_p14']:
    sel=selection['best_overall'] if selection['best_overall']['name']!='P14_incumbent' else SPECS[1];forced=True
o5={'run_test':RUN_TEST,'improved_over_p14':selection['improved_over_p14'],'smoke_forced':forced,'spec':sel}
if RUN_TEST and (selection['improved_over_p14'] or forced):
    d=sel['depth'];parts={}
    for nme in sorted(sel['w']):
        if nme=='P14':assert d<=30;parts[nme]=X14s[:,:d]
        else:parts[nme]=get_scores(f'{nme}_test_d{d}',*CKPT[nme],[QTEST[i] for i in TE],kT[:,:d].copy())
    final=predict(kT,lT,parts,sel)
    sub=submission_df(test,final);(OUT/'selected').mkdir(exist_ok=True);csvp=OUT/'selected'/f'{STUDENT_ID}_final.csv';atomic_csv(csvp,sub)
    back=pd.read_csv(csvp,dtype=str);ic=[f'item_id_{k}' for k in range(1,11)]
    checks={'rows':len(back)==len(test),'columns':list(back.columns)==['query_id']+ic,'query_order':back.query_id.tolist()==[x['query_id'] for x in test],
            'query_unique':bool(back.query_id.is_unique),'no_missing':int(back.isna().sum().sum())==0,'items_in_catalog':bool(back[ic].isin(set(doc_ids)).all().all()),
            'items_unique_per_row':bool((back[ic].nunique(axis=1)==10).all()),'reread_equal':back.equals(sub)}
    reload={n:(np.load(OUT/f'{n}_test_d{d}_scores.npy') if n!='P14' else X14s[:,:d]) for n in sel['w']}
    checks['reproducible_from_saved_scores']=bool(np.array_equal(predict(kT,lT,reload,sel),final))
    o5.update(csv=str(csvp),sha256=sha_file(csvp),checks=checks,
              top1_changed_vs_p14=float((final[:,0]!=inc_test[TE,0]).mean()),
              top10_overlap_vs_p14=float(np.mean([len(set(a)&set(b)) for a,b in zip(final[:,:10],inc_test[TE,:10])])))
    assert all(checks.values()),checks
    p=OUT/'selected_test_top200.npz'
    with p.with_suffix('.tmp').open('wb') as fh:np.savez_compressed(fh,indices=final,query_ids=np.array([x['query_id'] for x in test]),catalog_ids=doc_ids)
    p.with_suffix('.tmp').replace(p)
else:
    o5.update(csv=o0['p14_selected_csv'],sha256=o0['p14_selected_csv_sha256'],note='No tune R@10 improvement over Phase 14: Phase 14 submission kept unchanged.')
write_json('O5_test.json',o5);event('O5_done',**{k:o5[k] for k in ('csv','sha256','improved_over_p14','smoke_forced')})
print(json.dumps(o5,indent=2,default=str))

# %% [md]
# ## 정리 — 요약, 자원 최고값, 결과 zip (checkpoint·토큰·입력 zip 제외)

# %%
resource_guard()
summary={'run_tag':RUN_TAG,'smoke':SMOKE,'elapsed_minutes':now(),'o0':o0,'mining':gstats,
         'O1':{k:v for k,v in O1.items() if k not in ('identity','curve')},'O3':{k:v for k,v in O3.items() if k not in ('identity','curve')},
         'selection':selection,'o5':o5,'resource_peaks':PEAK,'checkpoints':{n:{'path':str(CKPT[n][0]),'sha256':CKPT[n][1]} for n in CKPT}}
write_json('phase15_summary.json',summary)
def pack_archive():
    dst=ROOT/f'phase15_{RUN_TAG}{"_smoke" if SMOKE else ""}_results.zip';tmp=dst.with_suffix('.tmp')
    files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and 'checkpoints' not in p.relative_to(OUT).parts and not p.name.endswith(('.tmp','.lock','.pt','.flag'))]
    est=sum(p.stat().st_size for p in files)/2**30
    assert shutil.disk_usage(ROOT).free/2**30-est>=LIM['host_disk_gib'],'No disk room for results zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(OUT))
    tmp.replace(dst);return dst
zp=pack_archive();print('RESULTS ZIP:',zp,round(zp.stat().st_size/2**20,1),'MiB')
event('phase15_completed',zip=str(zp),zip_mib=round(zp.stat().st_size/2**20,1),selected=selection['selected']['name'],improved=selection['improved_over_p14'],peaks=PEAK)
