# Source: QUESTAR_EmoFilm_v23_7_2_1_Matched_Temporal_Specificity_executed.ipynb
# Converted from executed notebook; cell outputs omitted. Run as a script.

# %% Source cell 1
import os,sys,json,hashlib,itertools,time,re,gc,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
# Set QRS_ROOT to the local artifact workspace before running.
ROOT=Path(os.getenv('QRS_ROOT',os.getcwd()))
SOURCE=Path(os.getenv('QUESTAR_V2353_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_5_3_expanded_preparation')))
BENCH_OUT=Path(os.getenv('QUESTAR_V2361_R1_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_6_1_R1_verified_repair')))
RESULTS=ROOT/'QRS_fMRI_Colab_Results'
PHASE_A=Path(os.getenv('QUESTAR_V2372_OUT',str(RESULTS/'v23_7_2_matched_retraining')))
OUT=Path(os.getenv('QUESTAR_V23721_OUT',str(RESULTS/'v23_7_2_1_temporal_specificity')))
assert PHASE_A.is_dir(), PHASE_A
for p in (SOURCE,BENCH_OUT,PHASE_A,RESULTS/'v23_6_2_quality_utility_calibration',RESULTS/'v23_6_2_quality_utility',RESULTS/'v23_7_1_frozen_neural_contribution'):
    assert not OUT.resolve().is_relative_to(p.resolve()) and not p.resolve().is_relative_to(OUT.resolve())
for d in ['audit','models','fit_records','utility_records','eval_records','metrics','reports']: (OUT/d).mkdir(parents=True,exist_ok=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:',DEVICE,'Output:',OUT)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def atomic_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=lambda z:z.item() if isinstance(z,np.generic) else (_ for _ in ()).throw(TypeError(type(z).__name__))));os.replace(tmp,p)
protocol=json.loads((SOURCE/'protocol.json').read_text());assert digest(protocol['config'])==protocol['sha256']
summary_source=json.loads((SOURCE/'reports/dataset_preparation_summary.json').read_text());assert summary_source['protocol_hash']==protocol['sha256']
assert summary_source['verified_acquisitions']==319 and summary_source['compat_windows']==25520
assert not summary_source['reserved_values_opened'] and not summary_source['training_performed']
manifest_path=SOURCE/'audit/feature_manifest.csv'
manifest=pd.read_csv(manifest_path,dtype={'viewer':str,'film':str,'session':str,'run':str},keep_default_na=False)
manifest=manifest.loc[manifest['status'].eq('verified')].sort_values(['film','viewer']).reset_index(drop=True)
TEST=['BetweenViewings','Spaceman','ToClaireFromSonny']
assert len(manifest)==319 and not manifest.duplicated(['viewer','film']).any()
assert not set(manifest['film'])&set(TEST)
assert manifest['viewer'].nunique()==29 and manifest['film'].nunique()==11
assert set(manifest['compat_windows'].astype(int))=={80}
assert protocol['config']['window']==15 and protocol['config']['lag_s']==5. and protocol['config']['grid']==[4,4,3]
CFG=dict(version='23.6.1',window=15,lag_s=5.,max_windows_per_run=80,split_seed=177,film_split_seed=178,alphas=[1.,10.,100.],epochs=6,seeds=[1930,1947,2903],batch_size=128,learning_rate=.0008,weight_decay=.01,quality_quantile=.9,variants=['questar_sparse_proxy','without_sparse_mask','without_gate','without_position','without_attention_pool','direct_regression'],training_corruption_seeds=[31001,31002,31003,31004,31005,31006],validation_corruption_seeds=[41001],evaluation_corruption_seeds=[51001,51002,51003,51004,51005])
ROB=dict(levels={'gaussian':[.1,.25,.5,1.], 'spikes':[1.,2.,4.,8.], 'dropout':[.05,.1,.2,.4], 'discontinuity':[1,2,4,6]},spike_fraction=.01,discontinuity_fraction=.05)
SOURCE_CFG_HASH=digest({'preparation':protocol['sha256'],'manifest':sha(manifest_path),'config':CFG,'robustness':ROB})
print('[PASS] source protocol and 319 verified acquisition records',SOURCE_CFG_HASH)

# %% Source cell 2
SEQ=[];raw_index={};verified_hashes=[]
for row in manifest.to_dict('records'):
    p=Path(row['cache_path']); p=SOURCE/'cache'/p.name
    assert p.is_file() and p.resolve().is_relative_to((SOURCE/'cache').resolve())
    assert sha(p)==row['cache_sha256'],p
    with np.load(p,allow_pickle=False) as a:
        g=a['grid'];idx=a['compat_indices'];ends=a['anchor'][idx];t=a['target_seconds'][idx];y=a['y'][idx]
        tr=float(a['tr']);on=float(a['onset']);dur=float(a['duration'])
        assert hashlib.sha256(g.tobytes()).hexdigest()==row['grid_sha256']
        assert g.ndim==2 and g.shape[1]==48 and np.isfinite(g).all()
        assert len(idx)==len(ends)==len(t)==len(y)==80 and np.all(np.diff(ends)>0)
        assert np.isfinite(y).all() and np.isfinite(t).all() and ends.min()>=14 and ends.max()<len(g)
        np.testing.assert_allclose(t,ends*tr-on-5.,atol=1e-4,rtol=0)
        assert np.array_equal(idx,np.unique(np.linspace(0,len(a['anchor'])-1,80).astype(int)))
    key=(row['film'],row['viewer']);raw_index[key]=dict(grid=g,ends=ends,time=t,y=y)
    w=np.stack([g[e-14:e+1] for e in ends]).astype('float32')
    q=np.abs(np.diff(w,axis=1)).mean((1,2))
    SEQ.append(dict(film=key[0],viewer=key[1],y=y,time=t,windows=w,quality=q))
    verified_hashes.append(dict(film=key[0],viewer=key[1],cache_sha256=row['cache_sha256'],windows=len(y)))
assert len(SEQ)==319 and sum(len(r['y']) for r in SEQ)==25520
pd.DataFrame(verified_hashes).to_csv(OUT/'audit/cache_verification.csv',index=False)
SEQ_INDEX={(r['film'],r['viewer']):r for r in SEQ}
print('[PASS] cache hashes, anchors and 25,520 windows')

# %% Source cell 3
def build_folds(seq):
    viewers=sorted({r['viewer'] for r in seq});films=sorted({r['film'] for r in seq})
    assert len(viewers)==29 and len(films)==11
    vg=[a.tolist() for a in np.array_split(np.random.default_rng(CFG['split_seed']).permutation(viewers),5)]
    fg=[a.tolist() for a in np.array_split(np.random.default_rng(CFG['film_split_seed']).permutation(films),4)]
    folds=[];audit=[]
    for i in range(5):
        vs={'evaluation':set(vg[i]),'validation':set(vg[(i+1)%5])};vs['train']=set(viewers)-vs['evaluation']-vs['validation']
        for j in range(4):
            fs={'evaluation':set(fg[j]),'validation':set(fg[(j+1)%4])};fs['train']=set(films)-fs['evaluation']-fs['validation']
            fid=f'p{i+1}_f{j+1}'
            roles={k:[r for r in seq if r['viewer'] in vs[k] and r['film'] in fs[k]] for k in vs}
            for a,b in itertools.combinations(vs,2):assert vs[a].isdisjoint(vs[b]) and fs[a].isdisjoint(fs[b])
            for k,rr in roles.items():
                assert len(rr)==len(vs[k])*len(fs[k])
                audit.extend(dict(fold=fid,role=k,viewer=r['viewer'],film=r['film']) for r in rr)
            folds.append(dict(id=fid,roles=roles))
    a=pd.DataFrame(audit);e=a[a['role'].eq('evaluation')]
    assert len(folds)==20 and len(e)==319 and not e.duplicated(['viewer','film']).any()
    assert set(zip(e['viewer'],e['film']))==set((r['viewer'],r['film']) for r in seq)
    return folds,audit,vg,fg
FOLDS,roles_audit,GROUPS,FILM_GROUPS=build_folds(SEQ)
audit=pd.DataFrame(roles_audit);audit.to_csv(OUT/'audit/expanded_fold_assignments.csv',index=False)
print('Participant groups',GROUPS,'Film groups',FILM_GROUPS)
print(audit.groupby(['fold','role']).size().unstack().to_string())

# %% Source cell 4
def time_feat(t):
 z=np.asarray(t,dtype=np.float64)/600.0
 return np.column_stack([np.ones(len(z)),z,z*z,np.sin(2*np.pi*z),np.cos(2*np.pi*z),np.sin(4*np.pi*z),np.cos(4*np.pi*z)])
def rows_for(fold,role):return [SEQ_INDEX[(r['film'],r['viewer'])] for r in fold['roles'][role]]
def flat_pack(rows):
 return np.concatenate([r['windows'] for r in rows]),np.concatenate([r['y'] for r in rows]),np.concatenate([time_feat(r['time']) for r in rows]),np.concatenate([r['quality'] for r in rows])
def run_mae(rows,p):
 at=0;out=[]
 for r in rows:
  n=len(r['y']);out.append(float(np.mean(np.abs(r['y']-p[at:at+n]))));at+=n
 assert at==len(p)
 return float(np.mean(out))

# %% Source cell 5
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from torch.autograd import Function

class QUESTARSparseProxy(nn.Module):
 def __init__(self):
  super().__init__();self.proj=nn.Linear(48,48);self.pos=nn.Parameter(torch.zeros(1,15,48));self.cls=nn.Parameter(torch.zeros(1,1,48))
  self.att=nn.MultiheadAttention(48,4,batch_first=True);self.norm=nn.LayerNorm(48)
  self.ff=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,48));self.ffnorm=nn.LayerNorm(48)
  self.pool=nn.MultiheadAttention(48,4,batch_first=True);self.poolnorm=nn.LayerNorm(48)
  self.head=nn.Sequential(nn.Linear(55,64),nn.GELU(),nn.Linear(64,1))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
  j=torch.arange(15);self.register_buffer('mask',(j[:,None]-j[None,:]).abs()>2,persistent=False)
 def forward(self,x,t,q,domain=False):
  # Proxy-based quality gate; do not call it verified artifact rejection.
  z=(self.proj(x)+self.pos)*(1-0.5*torch.sigmoid((q-1)*2)).view(-1,1,1)
  u,_=self.att(z,z,z,attn_mask=self.mask,need_weights=False)
  z=self.norm(z+u);z=self.ffnorm(z+self.ff(z))
  h,_=self.pool(self.cls.expand(len(z),-1,-1),z,z,need_weights=False)
  h=self.poolnorm(self.cls.expand(len(z),-1,-1)+h).squeeze(1)
  return self.head(torch.cat((h,t),-1)).squeeze(-1),None

# %% Source cell 7
from collections import Counter
import tempfile, shutil, uuid
vgmap={p:i for i,g in enumerate(GROUPS) for p in g}
fgmap={f:i for i,g in enumerate(FILM_GROUPS) for f in g}
def pair(r):return (r['viewer'],r['film'])
def pairset(rows):return {pair(r) for r in rows}
def pairs_json(rows):return [list(k) for k in sorted(pairset(rows))]
INNER={}; OUTER_PLAN={}; plan_rows=[]
for fold in FOLDS:
    fid=fold['id']; tr,va,ev=[rows_for(fold,k) for k in ('train','validation','evaluation')]
    tkeys=pairset(tr); tp={r['viewer'] for r in tr}; tf={r['film'] for r in tr}
    for other in (va,ev):
        assert tp.isdisjoint(r['viewer'] for r in other) and tf.isdisjoint(r['film'] for r in other)
    pv=sorted({vgmap[r['viewer']] for r in tr}); ff=sorted({fgmap[r['film']] for r in tr})
    assert len(pv)==3 and len(ff)==2, fid
    seen=Counter(); splits=[]
    for hp,hf in itertools.product(pv,ff):
        tv=tuple(i for i in pv if i!=hp); tfold=next(j for j in ff if j!=hf)
        iid='P'+'-'.join(str(i+1) for i in tv)+'_F'+str(tfold+1)
        train=[r for r in tr if vgmap[r['viewer']] in tv and fgmap[r['film']]==tfold]
        hold=[r for r in tr if vgmap[r['viewer']]==hp and fgmap[r['film']]==hf]
        assert train and hold and pairset(train)<=tkeys and pairset(hold)<=tkeys
        assert {r['viewer'] for r in train}.isdisjoint(r['viewer'] for r in hold)
        assert {r['film'] for r in train}.isdisjoint(r['film'] for r in hold)
        if iid in INNER: assert pairs_json(INNER[iid])==pairs_json(train), iid
        else: INNER[iid]=train
        seen.update(pairset(hold)); splits.append(dict(inner_id=iid,hold=hold))
        for r in train:plan_rows.append(dict(outer_fold=fid,inner_id=iid,role='fit',viewer=r['viewer'],film=r['film'],hold_viewer_group=hp+1,hold_film_group=hf+1))
        for r in hold:plan_rows.append(dict(outer_fold=fid,inner_id=iid,role='oof',viewer=r['viewer'],film=r['film'],hold_viewer_group=hp+1,hold_film_group=hf+1))
    assert set(seen)==tkeys and set(seen.values())=={1}, fid
    OUTER_PLAN[fid]=splits
assert len(INNER)==40 and sum(map(len,OUTER_PLAN.values()))==120
plan=pd.DataFrame(plan_rows);plan.to_csv(OUT/'audit/nested_crossfit_plan.csv',index=False)
assert sum(len(rows_for(f,'train')) for f in FOLDS)==319*6

def publish(src,dst):
    # Serialize on local disk first; stage/copy/verify before publishing. Never overwrite a conflict.
    src,dst=Path(src),Path(dst); h=sha(src);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        assert dst.is_file() and sha(dst)==h, f'Conflicting destination: {dst}'
        return h
    stage=dst.parent/('.stage-'+uuid.uuid4().hex+'-'+dst.name)
    try:
        with src.open('rb') as a,stage.open('xb') as b:shutil.copyfileobj(a,b)
        assert sha(stage)==h, f'Stage hash mismatch: {dst}'
        assert not dst.exists(), f'Concurrent writer: {dst}'
        os.replace(stage,dst)
        assert sha(dst)==h, f'Published hash mismatch: {dst}'
    finally:
        if stage.exists():stage.unlink()
    return h

def save_new(dst,writer):
    with tempfile.TemporaryDirectory(prefix='questar2362-') as td:
        p=Path(td)/Path(dst).name
        writer(p); assert p.is_file()
        return publish(p,dst)

def json_new(dst,obj):
    return save_new(dst,lambda p:p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)))



# %% Source cell 8
ARMS=['dynamic','static','temporal']
SEEDS=[1930,1947,2903]
INNER_SEED=1930
WG=np.array([0.,.1,.25,.5,.75,1.])
UCFG=dict(utility_features=['baseline','residual','abs_residual','residual_squared','baseline_times_residual','time_z','time_z2','time_sin1','time_cos1','time_sin2','time_cos2'],utility_clip=5.,utility_ridge_alpha=.01)
PROTOCOL=dict(version='23.7.2',source_hash=SOURCE_CFG_HASH,arms=ARMS,seeds=SEEDS,inner_seed=INNER_SEED,epochs=6,alpha=10.,optimizer='AdamW',lr=.0008,weight_decay=.01,batch=128,training='clean only; fixed final epoch',utility=UCFG,weight_grid=WG.tolist(),static='whole acquisition grid mean; retrospective',temporal='zero normalized BOLD and zero change proxy',outer={f['id']:{k:pairs_json(rows_for(f,k)) for k in ('train','validation','evaluation')} for f in FOLDS},inner={k:pairs_json(v) for k,v in INNER.items()},inner_oof={k:[dict(inner_id=x['inner_id'],hold=pairs_json(x['hold'])) for x in v] for k,v in OUTER_PLAN.items()})
PHASE_A_PROTOCOL=PROTOCOL
PHASE_A_HASH=digest(PHASE_A_PROTOCOL)
old=json.loads((PHASE_A/'audit/protocol.json').read_text())
assert old==dict(sha256=PHASE_A_HASH,config=PHASE_A_PROTOCOL), 'Phase A protocol mismatch'
old_summary=json.loads((PHASE_A/'reports/summary.json').read_text())
assert old_summary['status']=='MATCHED_RETRAINING_PHASE_A_COMPLETE' and old_summary['protocol_hash']==PHASE_A_HASH and not old_summary['reserved_values_opened']
BASE_ARMS=ARMS.copy()
NEW_ARMS=['window_static','past_static','circular_shift','phase_surrogate']
ARMS=BASE_ARMS+NEW_ARMS
PERTURB_SEED=23721
# Verify Phase A records without writing to its directory.
PHASE_A_RECORD_HASHES={}
for arm in BASE_ARMS:
    for kind,key,seed,rows in ([('inner',k,INNER_SEED,v) for k,v in INNER.items()]+[('outer',f['id'],seed,rows_for(f,'train')) for f in FOLDS for seed in SEEDS]):
        fid=f'{arm}_{kind}_{key}_{seed}'
        p=PHASE_A/'fit_records'/f'{fid}.json';rec=json.loads(p.read_text())
        assert rec['protocol_hash']==PHASE_A_HASH and rec['fit_id']==fid and rec['pairs']==pairs_json(rows)
        assert Path(rec['checkpoint']).name==rec['checkpoint']
        assert sha(PHASE_A/'models'/rec['checkpoint'])==rec['sha256'],fid
        PHASE_A_RECORD_HASHES[str(p.relative_to(PHASE_A))]=sha(p)
    for f in FOLDS:
        fid=f['id']; p=PHASE_A/'utility_records'/f'{arm}_{fid}.json';rec=json.loads(p.read_text())
        hashes={x['inner_id']:PHASE_A_RECORD_HASHES[f'fit_records/{arm}_inner_{x["inner_id"]}_{INNER_SEED}.json'] for x in OUTER_PLAN[fid]}
        assert rec['protocol_hash']==PHASE_A_HASH and rec['pairs']==pairs_json(rows_for(f,'train')) and rec['inner_hashes']==hashes
        PHASE_A_RECORD_HASHES[str(p.relative_to(PHASE_A))]=sha(p)
        for seed in SEEDS:
            ep=PHASE_A/'eval_records'/f'{arm}_{fid}_{seed}.json';er=json.loads(ep.read_text());rr=er['rows']
            assert er['protocol_hash']==PHASE_A_HASH and er['fit_hash']==PHASE_A_RECORD_HASHES[f'fit_records/{arm}_outer_{fid}_{seed}.json'] and er['utility_hash']==sha(p)
            assert len(rr)==len(rows_for(f,'evaluation')) and {(a['viewer'],a['film']) for a in rr}==pairset(rows_for(f,'evaluation'))
            assert all(a['arm']==arm and a['seed']==seed and a['fold']==fid and all(np.isfinite(a[k]) and a[k]>=0 for k in ('time_only','original','constant','utility','weight')) and a['weight']<=1 for a in rr)
            PHASE_A_RECORD_HASHES[str(ep.relative_to(PHASE_A))]=sha(ep)
assert len(PHASE_A_RECORD_HASHES)==540
PROTOCOL=dict(version='23.7.2.1',phase_a_hash=PHASE_A_HASH,phase_a_records=PHASE_A_RECORD_HASHES,source_hash=SOURCE_CFG_HASH,arms=ARMS,matched_config=PHASE_A_PROTOCOL,perturb_seed=PERTURB_SEED,transforms=dict(window_static='mean of 15 observed volumes repeated',past_static='cumulative grid mean through anchor inclusive repeated',circular_shift='whole grid circular roll by deterministic acquisition-specific offset between 25 and 75 percent of grid length',phase_surrogate='whole grid rFFT shared random phase across 48 channels; DC and Nyquist unchanged'),bootstrap_draws=5000,bootstrap_seed=23721,primary_controls=NEW_ARMS,scope='exploratory conditional on observed films and fits; retrospective consensus target')
PH=digest(PROTOCOL)
p=OUT/'audit/protocol.json'
if p.exists(): assert json.loads(p.read_text())==dict(sha256=PH,config=PROTOCOL)
else: json_new(p,dict(sha256=PH,config=PROTOCOL))
print('[PASS] Phase A: 300 fit records and checkpoint hashes, 60 utility records, 180 evaluation records')
print('Protocol:',PH,'new fits:',len(NEW_ARMS)*(len(INNER)+len(FOLDS)*len(SEEDS)))

# %% Source cell 10
def control_rng(key,arm):
    seed=int(digest([PERTURB_SEED,list(key),arm])[:16],16)
    return np.random.default_rng(seed)

def surrogate_grid(g,key,arm):
    n=len(g); rng=control_rng(key,arm)
    if arm=='circular_shift':
        offset=int(rng.integers(int(np.ceil(n*.25)),int(np.floor(n*.75))+1))
        return np.roll(g,offset,axis=0),offset
    assert arm=='phase_surrogate'
    f=np.fft.rfft(g.astype(np.float64),axis=0)
    phase=rng.uniform(-np.pi,np.pi,len(f));phase[0]=0
    if n%2==0:phase[-1]=0
    z=np.fft.irfft(f*np.exp(1j*phase[:,None]),n=n,axis=0)
    return z.astype(np.float32),None

def control_windows(g,ends,arm,key):
    ends=np.asarray(ends,dtype=int)
    assert ends.min()>=14 and ends.max()<len(g)
    if arm=='window_static':
        m=np.stack([g[e-14:e+1].mean(0) for e in ends])
        return np.repeat(m[:,None,:],15,axis=1).astype(np.float32),None
    if arm=='past_static':
        m=np.cumsum(g,axis=0,dtype=np.float64)[ends]/(ends[:,None]+1)
        return np.repeat(m[:,None,:],15,axis=1).astype(np.float32),None
    z,offset=surrogate_grid(g,key,arm)
    return np.stack([z[e-14:e+1] for e in ends]).astype(np.float32),offset

# Synthetic odd/even grid tests and future exclusion.
for n in (99,100):
    g=np.random.default_rng(n).normal(size=(n,48)).astype(np.float32);ends=np.array([14,35,60]);key=('synthetic','test')
    for arm in NEW_ARMS:
        x,off=control_windows(g,ends,arm,key)
        assert x.shape==(3,15,48) and np.isfinite(x).all()
        np.testing.assert_array_equal(x,control_windows(g,ends,arm,key)[0])
        if arm.endswith('static'):
            assert np.all(np.diff(x,axis=1)==0)
            altered=g.copy();altered[61:]+=1000
            np.testing.assert_array_equal(x,control_windows(altered,ends,arm,key)[0])
        else:
            z,_=surrogate_grid(g,key,arm)
            np.testing.assert_allclose(np.abs(np.fft.rfft(z,axis=0)),np.abs(np.fft.rfft(g,axis=0)),atol=2e-5,rtol=2e-5)
            np.testing.assert_allclose(z.mean(0),g.mean(0),atol=2e-6)
    np.testing.assert_allclose(control_windows(g,ends,'window_static',key)[0][:,0],np.stack([g[e-14:e+1].mean(0) for e in ends]))
    np.testing.assert_allclose(control_windows(g,ends,'past_static',key)[0][:,0],np.stack([g[:e+1].mean(0) for e in ends]),atol=2e-6)
print('[PASS] deterministic controls, static future exclusion and Fourier magnitude invariance')

# Cache only transformed matched windows; no new labels or anchors.
CONTROL_WINDOWS={}; transform_rows=[]
for arm in NEW_ARMS:
    for key,a in raw_index.items():
        x,offset=control_windows(a['grid'],a['ends'],arm,key)
        assert x.shape==(80,15,48) and np.isfinite(x).all()
        CONTROL_WINDOWS[(arm,key)]=x
        transform_rows.append(dict(arm=arm,film=key[0],viewer=key[1],offset_volumes=offset,grid_volumes=len(a['grid']),window_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
pd.DataFrame(transform_rows).to_csv(OUT/'audit/transform_inventory.csv',index=False)
print('[PASS] prepared',len(CONTROL_WINDOWS),'acquisition-control arrays')

# %% Source cell 12
def arm_pack(rows,arm):
    assert arm in NEW_ARMS
    _,y,t,_=flat_pack(rows)
    x=np.concatenate([CONTROL_WINDOWS[(arm,(a['film'],a['viewer']))] for a in rows])
    q=np.abs(np.diff(x,axis=1)).mean((1,2))
    assert np.isfinite(x).all() and np.isfinite(q).all()
    if arm.endswith('static'): assert np.all(q==0)
    return x,y,t,q

def normalize(x,q,ck):
    return ((x-ck['mean'])/ck['std']).astype(np.float32),(q/ck['qs']).astype(np.float32)

def fit_id(arm,kind,key,seed): return f'{arm}_{kind}_{key}_{seed}'
def load_fit(arm,kind,key,seed,rows):
    fid=fit_id(arm,kind,key,seed); p=OUT/'fit_records'/f'{fid}.json'
    if not p.exists(): return None
    rec=json.loads(p.read_text());assert rec['protocol_hash']==PH and rec['fit_id']==fid and rec['pairs']==pairs_json(rows)
    assert Path(rec['checkpoint']).name==rec['checkpoint']
    path=OUT/'models'/rec['checkpoint'];assert sha(path)==rec['sha256']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['protocol_hash']==PH and ck['fit_id']==fid
    return ck

def fit_model(arm,kind,key,seed,rows):
    existing=load_fit(arm,kind,key,seed,rows)
    if existing is not None:return existing
    fid=fit_id(arm,kind,key,seed)
    torch.manual_seed(seed);np.random.seed(seed)
    if DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed)
    x,y,t,q=arm_pack(rows,arm)
    base=Ridge(alpha=10.).fit(t,y)
    ck=dict(mean=x.reshape(-1,48).mean(0),std=np.maximum(x.reshape(-1,48).std(0),1e-5),qs=max(float(np.quantile(q,.9)),1e-5),scale=max(float(np.std(y-base.predict(t))),1e-5))
    x,q=normalize(x,q,ck)
    ds=TensorDataset(*[torch.as_tensor(z,dtype=torch.float32) for z in (x,t,q,(y-base.predict(t))/ck['scale'])])
    m=QUESTARSparseProxy().to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.01)
    history=[]
    for epoch in range(6):
        loader=DataLoader(ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed+epoch+1))
        m.train();total=0.;n=0
        for xx,tt,qq,yy in loader:
            xx,tt,qq,yy=[z.to(DEVICE) for z in (xx,tt,qq,yy)]
            opt.zero_grad(set_to_none=True);pred,_=m(xx,tt,qq);loss=nn.functional.mse_loss(pred,yy);assert torch.isfinite(loss)
            loss.backward();opt.step();total+=float(loss.detach())*len(yy);n+=len(yy)
        assert n==len(y);history.append(total/n)
    ck.update(state={k:v.detach().cpu() for k,v in m.state_dict().items()},coef=torch.tensor(base.coef_),intercept=float(base.intercept_),protocol_hash=PH,fit_id=fid)
    for k in ['mean','std']:ck[k]=torch.tensor(ck[k])
    name=f'{fid}_{uuid.uuid4().hex}.pt';h=save_new(OUT/'models'/name,lambda p:torch.save(ck,p))
    json_new(OUT/'fit_records'/f'{fid}.json',dict(protocol_hash=PH,fit_id=fid,pairs=pairs_json(rows),checkpoint=name,sha256=h,history=history))
    print('[FIT]',fid,flush=True)
    return load_fit(arm,kind,key,seed,rows)

def signals(ck,rows,arm):
    x,y,t,q=arm_pack(rows,arm)
    x,q=normalize(x,q,dict(mean=ck['mean'].numpy(),std=ck['std'].numpy(),qs=ck['qs']))
    m=QUESTARSparseProxy().to(DEVICE);m.load_state_dict(ck['state']);m.eval()
    out=[]
    with torch.inference_mode():
        for i in range(0,len(y),512):
            args=[torch.as_tensor(z[i:i+512],dtype=torch.float32,device=DEVICE) for z in (x,t,q)]
            r,_=m(*args);out.append(r.cpu().numpy())
    b=t@ck['coef'].numpy()+ck['intercept'];r=np.concatenate(out)*ck['scale']
    assert np.isfinite(r).all() and np.isfinite(b).all()
    return y,t,b,r


# %% Source cell 13
def utility_features(t,b,r):
    t=np.asarray(t,dtype=np.float64); b=np.asarray(b,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    X=np.column_stack([b,r,np.abs(r),r*r,b*r,t[:,1:]])
    assert X.shape==(len(r),len(UCFG['utility_features'])) and np.isfinite(X).all()
    return X

def gain_targets(y,b,r):
    y,b,r=map(lambda a:np.asarray(a,dtype=np.float64),(y,b,r))
    return np.abs(y-b)[:,None]-np.abs(y[:,None]-(b[:,None]+r[:,None]*WG[None,1:]))

def fit_utility(X,Y):
    sw=np.full(len(X),1./len(X));sc=StandardScaler().fit(X,sample_weight=sw)
    Z=np.clip(sc.transform(X),-5,5);reg=Ridge(alpha=.01).fit(Z,Y,sample_weight=sw)
    return dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=reg.coef_.tolist(),intercept=reg.intercept_.tolist())

def utility_weights(t,b,r,est):
    X=utility_features(t,b,r)
    Z=np.clip((X-np.asarray(est['mean']))/np.asarray(est['scale']),-UCFG['utility_clip'],UCFG['utility_clip'])
    pred=Z@np.asarray(est['coef']).T+np.asarray(est['intercept'])
    bounds=np.abs(r)[:,None]*WG[None,1:]
    pred=np.column_stack([np.zeros(len(r)),np.clip(pred,-bounds,bounds)])
    ix=np.argmax(pred,axis=1)
    w=WG[ix];best=pred[np.arange(len(r)),ix]
    assert np.isfinite(best).all() and (best>=0).all() and ((w>=0)&(w<=1)).all()
    return w,best



# %% Source cell 14
def utility_for(arm,fold):
    fid=fold['id']; p=OUT/'utility_records'/f'{arm}_{fid}.json'; X=[];Y=[]; hashes={}
    for split in OUTER_PLAN[fid]:
        iid=split['inner_id'];ck=fit_model(arm,'inner',iid,INNER_SEED,INNER[iid]);hashes[iid]=sha(OUT/'fit_records'/f'{fit_id(arm,"inner",iid,INNER_SEED)}.json')
        if not p.exists():
            y,t,b,r=signals(ck,split['hold'],arm);X.append(utility_features(t,b,r));Y.append(gain_targets(y,b,r))
    if p.exists():
        rec=json.loads(p.read_text());assert rec['protocol_hash']==PH and rec['inner_hashes']==hashes and rec['pairs']==pairs_json(rows_for(fold,'train'));return rec['estimator']
    X=np.concatenate(X);Y=np.concatenate(Y);assert len(X)==80*len(rows_for(fold,'train'))
    est=fit_utility(X,Y);json_new(p,dict(protocol_hash=PH,inner_hashes=hashes,pairs=pairs_json(rows_for(fold,'train')),estimator=est));return est

def evaluate(arm,fold,seed,est):
    fid=fold['id'];tr,va,ev=[rows_for(fold,k) for k in ('train','validation','evaluation')]
    ck=fit_model(arm,'outer',fid,seed,tr)
    fit_hash=sha(OUT/'fit_records'/f'{fit_id(arm,"outer",fid,seed)}.json');util_hash=sha(OUT/'utility_records'/f'{arm}_{fid}.json')
    p=OUT/'eval_records'/f'{arm}_{fid}_{seed}.json'
    if p.exists():
        rec=json.loads(p.read_text());assert rec['protocol_hash']==PH and rec['fit_hash']==fit_hash and rec['utility_hash']==util_hash
        assert {(a['viewer'],a['film']) for a in rec['rows']}==pairset(ev) and len(rec['rows'])==len(ev);return rec
    y,t,b,r=signals(ck,va,arm);constant=float(WG[np.argmin([np.mean(np.abs(y-b-w*r)) for w in WG])])
    y,t,b,r=signals(ck,ev,arm);w,_=utility_weights(t,b,r,est)
    preds=dict(time_only=b,original=b+r,constant=b+constant*r,utility=b+w*r)
    result=[];i=0
    for a in ev:
        j=i+len(a['y']);result.append(dict(viewer=a['viewer'],film=a['film'],arm=arm,fold=fid,seed=seed,weight=float(w[i:j].mean()),**{k:float(np.mean(np.abs(y[i:j]-v[i:j]))) for k,v in preds.items()}));i=j
    assert i==len(y)
    rec=dict(protocol_hash=PH,fit_hash=fit_hash,utility_hash=util_hash,constant_weight=constant,rows=result);json_new(p,rec);return rec

for arm in NEW_ARMS:
    for fold in FOLDS:
        est=utility_for(arm,fold)
        for seed in SEEDS:evaluate(arm,fold,seed,est)
        print('[FOLD COMPLETE]',arm,fold['id'],flush=True)


# %% Source cell 16
records=[]
for arm in BASE_ARMS:
    for f in FOLDS:
        for seed in SEEDS:
            p=PHASE_A/'eval_records'/f'{arm}_{f["id"]}_{seed}.json'
            assert sha(p)==PHASE_A_RECORD_HASHES[str(p.relative_to(PHASE_A))]
            records.extend(json.loads(p.read_text())['rows'])
for arm in NEW_ARMS:
    for f in FOLDS:
        est=utility_for(arm,f)
        for seed in SEEDS:records.extend(evaluate(arm,f,seed,est)['rows'])
D=pd.DataFrame(records);assert len(D)==319*len(ARMS)*len(SEEDS) and not D.duplicated(['arm','viewer','film','seed']).any()
D.to_csv(OUT/'metrics/acquisition_seed_metrics.csv',index=False)
A=D.groupby(['arm','viewer','film'],as_index=False)[['time_only','original','constant','utility','weight']].mean()
A.to_csv(OUT/'metrics/acquisition_metrics.csv',index=False)
V=A.groupby(['arm','viewer'],as_index=False)[['time_only','original','constant','utility','weight']].mean()
S=V.groupby('arm')[['time_only','original','constant','utility','weight']].mean();S.to_csv(OUT/'metrics/participant_balanced_summary.csv');print(S)
wide=V.pivot(index='viewer',columns='arm',values='utility');assert wide.shape==(29,len(ARMS))
rng=np.random.default_rng(23721);ix=rng.integers(0,29,size=(5000,29));out=[]
for control in NEW_ARMS:
    d=(wide[control]-wide.dynamic).to_numpy();mu=float(d.mean());boot=d[ix].mean(1);lo,hi=np.quantile(boot,[.025,.975]);p=(1+np.sum(np.abs(boot-mu)>=abs(mu)))/(len(boot)+1)
    out.append(dict(control=control,gain=mu,ci_low=float(lo),ci_high=float(hi),p_boot=float(p),viewers_positive=int((d>0).sum())))
T=pd.DataFrame(out);order=np.argsort(T.p_boot.to_numpy());p=T.p_boot.to_numpy()[order];q=np.minimum.accumulate((p*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];T['q_bh']=np.nan;T.loc[order,'q_bh']=np.minimum(q,1);T.to_csv(OUT/'metrics/paired_inference.csv',index=False);print(T)
loo=[]
for film in sorted(A.film.unique()):
    z=A[A.film.ne(film)].groupby(['arm','viewer']).utility.mean().unstack('arm')
    for control in NEW_ARMS:loo.append(dict(excluded_film=film,control=control,gain=float((z[control]-z.dynamic).mean())))
pd.DataFrame(loo).to_csv(OUT/'metrics/leave_one_film_out.csv',index=False)
# Check historical aggregate results against the original saved table.
old_s=pd.read_csv(PHASE_A/'metrics/participant_balanced_summary.csv',index_col='arm')
np.testing.assert_allclose(S.loc[BASE_ARMS,old_s.columns],old_s.loc[BASE_ARMS],atol=1e-12,rtol=0)
# Save descriptive seed-level and film-level paired contrasts.
seed_table=D.groupby(['arm','seed','viewer']).utility.mean().unstack('arm')
seed_rows=[dict(seed=int(seed),control=control,gain=float((z[control]-z.dynamic).mean())) for seed,z in seed_table.groupby(level='seed') for control in NEW_ARMS]
pd.DataFrame(seed_rows).to_csv(OUT/'metrics/seed_sensitivity.csv',index=False)
film_table=A.groupby(['arm','film','viewer']).utility.mean().unstack('arm')
film_rows=[dict(film=film,control=control,gain=float((z[control]-z.dynamic).mean())) for film,z in film_table.groupby(level='film') for control in NEW_ARMS]
pd.DataFrame(film_rows).to_csv(OUT/'metrics/film_sensitivity.csv',index=False)
summary=dict(status='MATCHED_TEMPORAL_SPECIFICITY_COMPLETE',protocol_hash=PH,phase_a_hash=PHASE_A_HASH,participants=29,films=11,acquisitions=319,reused_neural_fits=300,new_inner_fits=160,new_outer_fits=240,new_utility_estimators=80,reserved_values_opened=False,comparators_calibrated=False,scope=PROTOCOL['scope'],contrasts=T.to_dict('records'))
atomic_json(OUT/'reports/summary.json',summary);print(json.dumps(summary,indent=2))
