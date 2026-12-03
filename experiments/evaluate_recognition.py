# Source: QUESTAR_EmoFilm_v23_8_Final_Recognition_Validation_executed.ipynb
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
COMP=Path(os.getenv('QUESTAR_V23722_OUT',str(RESULTS/'v23_7_2_2_comparator_utility')))
RECOVERY=Path(os.getenv('QUESTAR_V236131_OUT',str(RESULTS/'v23_6_1_3_1_quality_metadata_recovery')))
OUT=Path(os.getenv('QUESTAR_V238_OUT',str(RESULTS/'v23_8_final_recognition_validation')))
assert COMP.is_dir() and RECOVERY.is_dir()
assert PHASE_A.is_dir(), PHASE_A
for p in (SOURCE,BENCH_OUT,PHASE_A,COMP,RECOVERY,RESULTS/'v23_7_2_1_temporal_specificity',RESULTS/'v23_6_2_quality_utility_calibration',RESULTS/'v23_6_2_quality_utility',RESULTS/'v23_7_1_frozen_neural_contribution'):
    assert not OUT.resolve().is_relative_to(p.resolve()) and not p.resolve().is_relative_to(OUT.resolve())
for d in ['audit','records','metrics','reports']: (OUT/d).mkdir(parents=True,exist_ok=True)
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

# %% Source cell 6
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



# %% Source cell 7
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from torch.autograd import Function

class GRL(Function):
 @staticmethod
 def forward(ctx,x,lamb):ctx.lamb=lamb;return x.view_as(x)
 @staticmethod
 def backward(ctx,grad):return -ctx.lamb*grad,None

def dynamic_graph(x,k=6):
 # x: B,T,R (R=48). Correlation across time within each 15-frame window.
 z=x-x.mean(dim=1,keepdim=True)
 norm=torch.sqrt((z*z).sum(dim=1,keepdim=True).clamp_min(1e-5))
 z=z/norm
 cor=torch.matmul(z.transpose(1,2),z).clamp(-1,1).abs()
 cor.diagonal(dim1=1,dim2=2).zero_()
 inds=cor.topk(min(k,cor.size(-1)),dim=-1).indices
 mask=torch.zeros_like(cor).scatter_(-1,inds,1.0)
 adj=cor*mask
 return adj/(adj.sum(dim=-1,keepdim=True).clamp_min(1e-6))

class TSceptionAdapted(nn.Module):
 def __init__(self):
  super().__init__()
  self.b3=nn.Conv1d(48,24,3,padding=1);self.b5=nn.Conv1d(48,24,5,padding=2);self.b7=nn.Conv1d(48,24,7,padding=3);self.spatial=nn.Linear(72,64)
  self.head=nn.Sequential(nn.Linear(64+7,48),nn.GELU(),nn.Linear(48,1));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,t,q,domain=False):
  h=torch.cat([nn.functional.gelu(f(x.transpose(1,2))).mean(-1) for f in (self.b3,self.b5,self.b7)],dim=-1);h=nn.functional.gelu(self.spatial(h));return self.head(torch.cat((h,t),-1)).squeeze(-1),None

class DFCGCNNInspired(nn.Module):
 def __init__(self):
  super().__init__();self.node=nn.Linear(2,32);self.graph=nn.Linear(32,48)
  self.head=nn.Sequential(nn.Linear(48+7,48),nn.GELU(),nn.Linear(48,1));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,t,q,domain=False):
  a=dynamic_graph(x);nodes=torch.stack((x.mean(1),x.std(1,unbiased=False)),-1)
  h=nn.functional.gelu(self.node(nodes));h=nn.functional.gelu(self.graph(torch.matmul(a,h))).mean(1)
  return self.head(torch.cat((h,t),-1)).squeeze(-1),None

class HEATAlignmentAdapted(nn.Module):
 def __init__(self,n_domains=8):
  super().__init__()
  self.local=nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.GELU(),nn.Conv1d(48,48,3,padding=1),nn.GELU())
  self.global_att=nn.MultiheadAttention(48,4,batch_first=True)
  self.fuse=nn.Linear(96,48)
  self.head=nn.Sequential(nn.Linear(48+7,48),nn.GELU(),nn.Linear(48,1))
  self.domain=nn.Sequential(nn.Linear(48,48),nn.GELU(),nn.Linear(48,n_domains))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,t,q,domain=False):
  l=self.local(x.transpose(1,2)).transpose(1,2)
  g,_=self.global_att(x,x,x,need_weights=False)
  h=nn.functional.gelu(self.fuse(torch.cat([l.mean(1),g.mean(1)],-1)))
  pred=self.head(torch.cat([h,t],-1)).squeeze(-1)
  dom=self.domain(GRL.apply(h,0.05)) if domain else None
  return pred,dom

class BolTInspired(nn.Module):
    # Local overlapping windows with shared attention and overlap averaging.
    def __init__(self):
        super().__init__(); self.proj=nn.Linear(48,48); self.pos=nn.Parameter(torch.zeros(1,15,48))
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(48,4,96,dropout=0.,batch_first=True) for _ in range(2)])
        self.head=nn.Sequential(nn.Linear(55,48),nn.GELU(),nn.Linear(48,1)); nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,t,q,domain=False):
        z=self.proj(x)+self.pos
        for block in self.blocks:
            starts=(0,4,8); pieces=[block(z[:,i:i+7]) for i in starts]
            z=sum(nn.functional.pad(p,(0,0,i,15-i-7)) for p,i in zip(pieces,starts))
            count=sum(nn.functional.pad(torch.ones_like(p[:,:,:1]),(0,0,i,15-i-7)) for p,i in zip(pieces,starts));z=z/count
        return self.head(torch.cat([z.mean(1),t],-1)).squeeze(-1),None
class CNNLSTMAdapted(nn.Module):
    def __init__(self):
        super().__init__();self.mix=nn.Conv1d(48,48,1);self.rnn=nn.LSTM(48,48,batch_first=True);self.head=nn.Sequential(nn.Linear(55,48),nn.GELU(),nn.Linear(48,1));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,t,q,domain=False):
        h,_=self.rnn(nn.functional.gelu(self.mix(x.transpose(1,2))).transpose(1,2));return self.head(torch.cat([h[:,-1],t],-1)).squeeze(-1),None
COMPARATORS={'bolt_inspired':BolTInspired,'tsception_adapted':TSceptionAdapted,'heat_alignment_adapted':HEATAlignmentAdapted,'dfc_gcnn_adapted':DFCGCNNInspired,'cnn_lstm_adapted':CNNLSTMAdapted}

MODEL_CLASSES={'dynamic':QUESTARSparseProxy,**COMPARATORS}
parameter_rows=[]
for name,cls in MODEL_CLASSES.items():
    m=cls(); pred,domain=m(torch.randn(4,15,48),torch.randn(4,7),torch.ones(4))
    assert pred.shape==(4,) and torch.isfinite(pred).all() and domain is None
    nn.functional.mse_loss(pred,torch.randn(4)).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    parameter_rows.append(dict(arm=name,total_parameters=sum(p.numel() for p in m.parameters()),parameters_with_gradient=sum(p.numel() for p in m.parameters() if p.grad is not None)))
    print('[PASS] forward/backward',name)
pd.DataFrame(parameter_rows).to_csv(OUT/'audit/parameter_counts.csv',index=False)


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
BASE_ARMS=['dynamic']
NEW_ARMS=list(COMPARATORS)
ARMS=BASE_ARMS+NEW_ARMS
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
assert len(PHASE_A_RECORD_HASHES)==180
# Hash implementation sources as well as the exact historical protocol.
IMPLEMENTATION_HASH='ba79803a77cb19d7f2f00603a8ba6a7cea2ecdb7b0e876d07147561a249f9bc9'
PROTOCOL=dict(version='23.7.2.2',phase_a_hash=PHASE_A_HASH,phase_a_records=PHASE_A_RECORD_HASHES,source_hash=SOURCE_CFG_HASH,arms=ARMS,matched_config=PHASE_A_PROTOCOL,implementation_hash=IMPLEMENTATION_HASH,comparator_objective='common residual MSE; HEAT domain head inactive',bootstrap_draws=5000,bootstrap_seed=23722,primary_controls=NEW_ARMS,scope='exploratory conditional on observed films and fits; retrospective consensus target')
PH=digest(PROTOCOL)
p=COMP/'audit/protocol.json'
assert json.loads(p.read_text())==dict(sha256=PH,config=PROTOCOL), 'Comparator protocol mismatch'
cs=json.loads((COMP/'reports/summary.json').read_text())
assert cs['status']=='COMPARATOR_UTILITY_CALIBRATION_COMPLETE' and cs['protocol_hash']==PH and not cs['reserved_values_opened']
COMP_HASH=PH
print('[PASS] Phase A and comparator protocols verified')


# %% Source cell 9
def arm_pack(rows,arm):
    assert arm in MODEL_CLASSES
    x,y,t,q=flat_pack(rows)
    q=np.abs(np.diff(x,axis=1)).mean((1,2))
    assert np.isfinite(x).all() and np.isfinite(q).all()
    return x,y,t,q

def normalize(x,q,ck):
    return ((x-ck['mean'])/ck['std']).astype(np.float32),(q/ck['qs']).astype(np.float32)



# %% Source cell 10
def utility_features(t,b,r):
    t=np.asarray(t,dtype=np.float64); b=np.asarray(b,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    X=np.column_stack([b,r,np.abs(r),r*r,b*r,t[:,1:]])
    assert X.shape==(len(r),len(UCFG['utility_features'])) and np.isfinite(X).all()
    return X

def gain_targets(y,b,r):
    y,b,r=map(lambda a:np.asarray(a,dtype=np.float64),(y,b,r))
    return np.abs(y-b)[:,None]-np.abs(y[:,None]-(b[:,None]+r[:,None]*WG[None,1:]))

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



# %% Source cell 12
SOURCE_HASHES={}; FITS={}; UTILS={}; EVALS={}
def read_record(root,rel):
    p=root/rel; h=sha(p); SOURCE_HASHES[str(p)]=h
    return json.loads(p.read_text()),h
for arm in ARMS:
    root,hist=(PHASE_A,PHASE_A_HASH) if arm=='dynamic' else (COMP,COMP_HASH)
    for kind,key,seed,rows in ([('inner',k,INNER_SEED,v) for k,v in INNER.items()]+[('outer',f['id'],seed,rows_for(f,'train')) for f in FOLDS for seed in SEEDS]):
        fid=f'{arm}_{kind}_{key}_{seed}'
        rec,h=read_record(root,f'fit_records/{fid}.json')
        assert rec['protocol_hash']==hist and rec['fit_id']==fid and rec['pairs']==pairs_json(rows)
        assert Path(rec['checkpoint']).name==rec['checkpoint']
        p=root/'models'/rec['checkpoint']; assert sha(p)==rec['sha256'],fid
        SOURCE_HASHES[str(p)]=rec['sha256']; FITS[arm,kind,key,seed]=(p,rec,h)
    for f in FOLDS:
        fid=f['id']; rec,h=read_record(root,f'utility_records/{arm}_{fid}.json')
        assert rec['protocol_hash']==hist and rec['pairs']==pairs_json(rows_for(f,'train'))
        assert rec['inner_hashes']=={x['inner_id']:FITS[arm,'inner',x['inner_id'],INNER_SEED][2] for x in OUTER_PLAN[fid]}
        UTILS[arm,fid]=(rec,h)
        for seed in SEEDS:
            er,eh=read_record(root,f'eval_records/{arm}_{fid}_{seed}.json')
            assert er['protocol_hash']==hist and er['utility_hash']==h and er['fit_hash']==FITS[arm,'outer',fid,seed][2]
            assert len(er['rows'])==len(rows_for(f,'evaluation')) and {pair(a) for a in er['rows']}==pairset(rows_for(f,'evaluation'))
            assert all(a['arm']==arm and a['fold']==fid and a['seed']==seed for a in er['rows'])
            EVALS[arm,fid,seed]=er
assert (len(FITS),len(UTILS),len(EVALS))==(600,120,360)
for root in (PHASE_A,COMP):
    for rel in ('audit/protocol.json','reports/summary.json'): SOURCE_HASHES[str(root/rel)]=sha(root/rel)
pd.DataFrame([dict(path=p,sha256=h) for p,h in SOURCE_HASHES.items()]).to_csv(OUT/'audit/artifact_integrity.csv',index=False)
print('[PASS]',len(FITS),'checkpoints;',len(UTILS),'utility records;',len(EVALS),'evaluation records')


# %% Source cell 13
from scipy.stats import rankdata, spearmanr, binomtest
from collections import defaultdict
REC_SUM=json.loads((RECOVERY/'reports/summary.json').read_text())
assert REC_SUM['scalar_acquisitions']==319
assert not REC_SUM['reserved_values_opened']
K=['viewer','session','film','run']
M=manifest[K].astype(str)
quality_path=RECOVERY/'audit/acquisition_quality.csv'
recovery_path=RECOVERY/'audit/public_recovery.csv'
S=pd.read_csv(quality_path,dtype=str,keep_default_na=False)
R=pd.read_csv(recovery_path,dtype=str,keep_default_na=False)
assert not S.duplicated(K+['metric']).any()
assert set(map(tuple,S[K].values))==set(map(tuple,M.values))
assert not set(S.film)&set(TEST)
assert REC_SUM['public_commit']=='cdf68fe448ad180a476fa2371473a1a6ed063774'
public_path=ROOT/'QRS_fMRI_Colab_Results/v23_5_2_dataset_audit/public_manifest.csv'
P=pd.read_csv(public_path,dtype=str,keep_default_na=False)
P=P[P.dataset.eq('ds004892')];assert set(P.commit)=={REC_SUM['public_commit']}
PSET=set(P.path)
rr=R[R.status.eq('official_bytes_retrieved')].set_index('public_path',verify_integrity=True)
for path,g in S.groupby('public_path'):
    assert path in PSET and path in rr.index and 'mriqc' in path.lower() and path.endswith('_bold.json')
    p=RECOVERY/'official_metadata'/path
    assert p.resolve().is_relative_to((RECOVERY/'official_metadata').resolve())
    h=sha(p); assert set(g.sha256)=={h} and rr.loc[path,'sha256']==h
    for k in K: assert set(g[k])=={rr.loc[path,k]}
    obj=json.loads(p.read_text())
    for row in g.itertuples(): assert np.isclose(float(row.value),float(obj[row.metric]),rtol=0,atol=1e-12)
S['value']=pd.to_numeric(S.value,errors='raise');assert np.isfinite(S.value).all()
Q=S.pivot(index=['viewer','film'],columns='metric',values='value').reset_index()
assert len(Q)==319 and Q.shape[1]==15 and Q.notna().all().all()
for p in (quality_path,recovery_path,public_path,RECOVERY/'reports/summary.json'): SOURCE_HASHES[str(p)]=sha(p)
for path in S.public_path.unique():
    p=RECOVERY/'official_metadata'/path; SOURCE_HASHES[str(p)]=sha(p)
Q.to_csv(OUT/'audit/verified_mriqc.csv',index=False)
print('[PASS] MRIQC source contents verified',len(Q))


# %% Source cell 14
def perturb(grid,mean,std,case,level,seed):
    rng=np.random.default_rng(seed); x=grid.copy(); n,f=x.shape
    if case=='gaussian': x+= (rng.standard_normal(x.shape)*std*level).astype(np.float32)
    elif case=='spikes':
        mask=rng.random(x.shape)<ROB['spike_fraction']; signs=rng.choice([-1,1],size=x.shape); x+= (mask*signs*std*level).astype(np.float32)
    elif case=='dropout': x=np.where(rng.random(x.shape)<level,mean,x).astype(np.float32)
    elif case=='discontinuity':
        # Fixed random onset locations across severity levels; longer blocks increase replacement.
        starts=rng.choice(n,size=max(1,int(n*ROB['discontinuity_fraction'])),replace=False)
        for st in starts: x[st:min(n,st+int(level))]=mean
    elif case!='clean': raise ValueError(case)
    assert np.isfinite(x).all(); return x

def windows_from_grid(raw,g):
    return np.stack([g[e-14:e+1] for e in raw['ends']]).astype('float32'),raw['time'],raw['y']



# %% Source cell 16
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import r2_score
CONDITIONS=[('clean',0.,0)]+[(k,float(v),seed) for k,vs in ROB['levels'].items() for v in vs for seed in CFG['evaluation_corruption_seeds']]
assert len(CONDITIONS)==81
VCONFIG=dict(version='23.8',source_hash=SOURCE_CFG_HASH,phase_a_hash=PHASE_A_HASH,comparator_hash=COMP_HASH,source_artifacts=SOURCE_HASHES,conditions=CONDITIONS,robustness=ROB,seed_mapping='evaluation seed + global sorted acquisition index * 100003',corruption_scale='dynamic checkpoint seed 1930 training mean and std; same across model seeds and architectures',normalization='historical unmodified',batch=512,bootstrap_draws=5000,bootstrap_seed=23800,primary='utility MAE',scope='retrospective development cohort; conditional on observed films and fits; consensus target',selected='dynamic utility-only; internal gate retained; external fidelity multiplier omitted',source_notebook_sha256='eb4b11776000317f95af9807fba2f555add7e17c3ba4177cc88dae4e3a67f642')
VCONFIG["implementation_hash"]='b46e00213d722049022f7790556b9b5166c8b185d7bb38b85a73880fb74f157d'
VH=digest(VCONFIG); p=OUT/'audit/protocol.json'
obj=json.loads(json.dumps(dict(sha256=VH,config=VCONFIG)))
if p.exists(): assert json.loads(p.read_text())==obj
else: json_new(p,obj)
IDX={pair(r):i for i,r in enumerate(SEQ)}
def get_ck(arm,fid,seed):
    p,rec,_=FITS[arm,'outer',fid,seed]; assert sha(p)==rec['sha256']
    ck=torch.load(p,map_location='cpu',weights_only=True)
    assert ck['fit_id']==rec['fit_id'] and ck['protocol_hash']==rec['protocol_hash']
    return ck

def safe_corr(x,y,rank=False):
    if rank: x,y=rankdata(x),rankdata(y)
    if np.std(x)==0 or np.std(y)==0:return np.nan
    return float(np.corrcoef(x,y)[0,1])
def metrics(y,p,full=False):
    y,p=np.asarray(y,dtype=float),np.asarray(p,dtype=float); d=y-p
    mse=float(np.mean(d*d)); out=dict(mae=float(np.mean(abs(d))),mse=mse,rmse=mse**.5)
    if full:
        vy,vp=np.var(y),np.var(p); den=vy+vp+(y.mean()-p.mean())**2
        out.update(pearson=safe_corr(y,p),spearman=safe_corr(y,p,True),ccc=float(2*np.mean((y-y.mean())*(p-p.mean()))/den) if den>0 else np.nan,r2=float(1-mse/vy) if vy>0 else np.nan)
    return out

def prepare(rows,case,level,seed,ref):
    xx=[]
    for row in rows:
        raw=raw_index[(row['film'],row['viewer'])]
        g=perturb(raw['grid'],ref['mean'].numpy(),ref['std'].numpy(),case,level,seed+IDX[pair(row)]*100003)
        x,t,y=windows_from_grid(raw,g); np.testing.assert_array_equal(y,row['y']);np.testing.assert_array_equal(t,row['time']);xx.append(x)
    return np.concatenate(xx)

def infer(m,ck,x,t,est):
    q=np.abs(np.diff(x,axis=1)).mean((1,2)); z,q=normalize(x,q,dict(mean=ck['mean'].numpy(),std=ck['std'].numpy(),qs=ck['qs']))
    rs=[]
    with torch.inference_mode():
        for i in range(0,len(t),512):
            r,_=m(*[torch.as_tensor(a[i:i+512],dtype=torch.float32,device=DEVICE) for a in (z,t,q)]);rs.append(r.cpu().numpy())
    r=np.concatenate(rs)*ck['scale'];b=t@ck['coef'].numpy()+ck['intercept'];w,_=utility_weights(t,b,r,est)
    assert np.isfinite(r).all() and np.isfinite(b).all()
    return b,r,w
# Synthetic metric and perturbation checks.
a=np.arange(20,dtype=float); assert metrics(a,a,True)['mae']==0 and np.isclose(metrics(a,a,True)['ccc'],1)
g=np.ones((40,48),dtype=np.float32); mu=np.zeros(48);sd=np.ones(48)
for case,level,seed in CONDITIONS:
    x=perturb(g,mu,sd,case,level,seed);assert np.array_equal(x,perturb(g,mu,sd,case,level,seed))
print('[PASS] validation protocol',VH)


# %% Source cell 17
# Preflight clean replay for ALL architectures, before corruption evaluation.
replay=[]
for f in FOLDS:
    fid=f['id']; rows=rows_for(f,'evaluation'); x,y,t,_=flat_pack(rows)
    for arm in ARMS:
        est=UTILS[arm,fid][0]['estimator']
        for seed in SEEDS:
            ck=get_ck(arm,fid,seed); m=MODEL_CLASSES[arm]().to(DEVICE);m.load_state_dict(ck['state']);m.eval()
            b,r,w=infer(m,ck,x,t,est); er=EVALS[arm,fid,seed]; saved={pair(a):a for a in er['rows']};at=0
            preds=dict(time_only=b,original=b+r,constant=b+er['constant_weight']*r,utility=b+w*r)
            for a in rows:
                j=at+len(a['y']);calc={k:metrics(y[at:j],v[at:j])['mae'] for k,v in preds.items()};calc['weight']=float(w[at:j].mean())
                err=max(abs(calc[k]-saved[pair(a)][k]) for k in calc);assert err<=2e-5,(arm,fid,seed,pair(a),err)
                replay.append(dict(arm=arm,fold=fid,seed=seed,viewer=a['viewer'],film=a['film'],max_difference=err));at=j
            del m
assert len(replay)==5742
pd.DataFrame(replay).to_csv(OUT/'audit/clean_replay.csv',index=False)
print('[PASS] all clean replays',len(replay),'max error',max(a['max_difference'] for a in replay))


# %% Source cell 19
def sync():
    if DEVICE.type=='cuda':torch.cuda.synchronize()
def record_paths(arm,fid,seed):
    p=OUT/'records'/f'{arm}_{fid}_{seed}.csv.gz';return p,p.with_suffix('.json')
def read_done(arm,fid,seed,rows):
    p,j=record_paths(arm,fid,seed)
    if not p.exists() and not j.exists():return None
    assert p.exists() and j.exists(),f'Incomplete record pair; inspect and move both files before retry: {p}'
    meta=json.loads(j.read_text());assert meta['protocol_hash']==VH and meta['sha256']==sha(p)
    d=pd.read_csv(p); assert len(d)==len(rows)*(81+3) and not d.duplicated(['viewer','film','case','level','perturb_seed','mode']).any()
    assert set(d.arm)=={arm} and set(d.fold)=={fid} and set(d.seed)=={seed}
    assert set(zip(d.viewer,d.film))==pairset(rows)
    assert set(zip(d.case,d.level,d.perturb_seed))==set(CONDITIONS)
    assert len(d[d['mode'].eq('utility')])==len(rows)*81
    assert np.isfinite(d[['mae','mse','rmse','weight','proxy','gate']]).all().all()
    return d,meta['latency']

def evaluate_frozen(arm,f,seed):
    fid=f['id'];rows=rows_for(f,'evaluation'); done=read_done(arm,fid,seed,rows)
    if done is not None:return done
    ck=get_ck(arm,fid,seed);ref=get_ck('dynamic',fid,1930);est=UTILS[arm,fid][0]['estimator'];er=EVALS[arm,fid,seed]
    m=MODEL_CLASSES[arm]().to(DEVICE);m.load_state_dict(ck['state']);m.eval(); x0,y,t,_=flat_pack(rows)
    for _ in range(3):infer(m,ck,x0[:80],t[:80],est)
    timing=[]
    for _ in range(10):
        sync();start=time.perf_counter();infer(m,ck,x0[:80],t[:80],est);sync();timing.append(time.perf_counter()-start)
    latency=dict(arm=arm,fold=fid,seed=seed,device=str(DEVICE),batch=80,parameters=sum(p.numel() for p in m.parameters()),median_ms=float(np.median(timing)*1000),p95_ms=float(np.quantile(timing,.95)*1000),windows_per_second=float(80/np.median(timing)))
    records=[]
    for case,level,ps in CONDITIONS:
        x=x0 if case=='clean' else prepare(rows,case,level,ps,ref)
        b,r,w=infer(m,ck,x,t,est);q=np.abs(np.diff(x,axis=1)).mean((1,2)); gate=1-.5/(1+np.exp(np.clip(-2*(q/ck['qs']-1),-80,80)))
        preds={'utility':b+w*r}
        if case=='clean':preds.update(time_only=b,original=b+r,constant=b+er['constant_weight']*r)
        at=0
        for a in rows:
            j=at+len(a['y'])
            for mode,p in preds.items():records.append(dict(arm=arm,fold=fid,seed=seed,viewer=a['viewer'],film=a['film'],case=case,level=level,perturb_seed=ps,mode=mode,weight=float(w[at:j].mean()),proxy=float(q[at:j].mean()),gate=float(gate[at:j].mean()),**metrics(y[at:j],p[at:j],case=='clean')))
            at=j
    d=pd.DataFrame(records);p,j=record_paths(arm,fid,seed)
    h=save_new(p,lambda dest:d.to_csv(dest,index=False,compression={'method':'gzip','mtime':0}));json_new(j,dict(protocol_hash=VH,sha256=h,latency=latency));del m
    print('[COMPLETE]',arm,fid,seed,flush=True)
    return read_done(arm,fid,seed,rows)
for f in FOLDS:
    for arm in ARMS:
        for seed in SEEDS:evaluate_frozen(arm,f,seed)


# %% Source cell 20
parts=[];lat=[]
for f in FOLDS:
    for arm in ARMS:
        for seed in SEEDS:
            d,l=read_done(arm,f['id'],seed,rows_for(f,'evaluation'));parts.append(d);lat.append(l)
D=pd.concat(parts,ignore_index=True); U=D[D['mode'].eq('utility')].copy(); C=D[D.case.eq('clean')].copy()
assert len(U)==465102 and len(C)==22968
assert not U.duplicated(['arm','viewer','film','seed','case','level','perturb_seed']).any()
D.to_csv(OUT/'metrics/acquisition_seed_metrics.csv.gz',index=False,compression='gzip')
M=['mae','mse','rmse','pearson','spearman','ccc','r2']
# Mean acquisition-level metrics: equal seed, film, participant weighting; not pooled RMSE/correlation.
S=C.groupby(['arm','mode','viewer'])[M].mean().groupby(['arm','mode']).mean();S.to_csv(OUT/'metrics/clean_summary.csv');print(S.to_string())
C.groupby(['arm','mode'])[M].count().to_csv(OUT/'metrics/clean_valid_counts.csv')
R=U.groupby(['arm','case','level','viewer'])[['mae','mse','rmse']].mean().groupby(['arm','case','level']).mean().reset_index();R.to_csv(OUT/'metrics/robustness_by_severity.csv',index=False)
L=pd.DataFrame(lat);L.to_csv(OUT/'metrics/latency.csv',index=False);print(L.groupby('arm')[['parameters','median_ms','windows_per_second']].median().to_string())
# Paired participant bootstrap, conditional on observed films and seeds.
rng=np.random.default_rng(23800);ix=rng.integers(0,29,(5000,29));tests=[]
def contrast(name,v,family):
    v=np.asarray(v,dtype=float);assert v.shape==(29,) and np.isfinite(v).all();m=float(v.mean());boot=v[ix].mean(1);lo,hi=np.quantile(boot,[.025,.975]);p=(1+np.sum(abs(boot-m)>=abs(m)))/(len(boot)+1)
    tests.append(dict(family=family,contrast=name,gain=m,ci_low=float(lo),ci_high=float(hi),p=float(p),viewers_positive=int((v>0).sum())))
for name,sub in [('clean',U[U.case.eq('clean')]),('corrupt',U[U.case.ne('clean')])]:
    w=sub.groupby(['viewer','arm']).mae.mean().unstack(); assert w.shape==(29,6)
    for arm in NEW_ARMS:contrast(arm+' minus dynamic '+name,w[arm]-w.dynamic,name)
# Excess error due to corruption, paired by participant.
a=U.groupby(['viewer','arm','case']).mae.mean().unstack('case'); a['degradation']=a.drop(columns='clean').mean(axis=1)-a.clean
w=a.degradation.unstack('arm')
for arm in NEW_ARMS:contrast(arm+' minus dynamic degradation',w[arm]-w.dynamic,'degradation')
T=pd.DataFrame(tests);T['q_bh']=np.nan
for family,g in T.groupby('family'):
    order=g.sort_values('p').index;p=T.loc[order,'p'].to_numpy();T.loc[order,'q_bh']=np.minimum(1,np.minimum.accumulate((p*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
T.to_csv(OUT/'metrics/paired_inference.csv',index=False);print(T.to_string(index=False))
for axis in ['seed','film']:
    w=U[U.case.eq('clean')].groupby([axis,'viewer','arm']).mae.mean().unstack('arm');o=[]
    for val,g in w.groupby(level=0):
        for arm in NEW_ARMS:o.append({axis:val,'control':arm,'gain':float((g[arm]-g.dynamic).mean())})
    z=pd.DataFrame(o);z.to_csv(OUT/f'metrics/{axis}_sensitivity.csv',index=False);print(z.to_string(index=False))
o=[]
for film in sorted(Q.film.unique()):
    w=U[U.case.eq('clean')&U.film.ne(film)].groupby(['viewer','arm']).mae.mean().unstack('arm')
    for arm in NEW_ARMS:o.append(dict(excluded_film=film,control=arm,gain=float((w[arm]-w.dynamic).mean())))
pd.DataFrame(o).to_csv(OUT/'metrics/leave_one_film_out.csv',index=False);print(pd.DataFrame(o).groupby('control').gain.agg(['min','max']).to_string())


# %% Source cell 21
# MRIQC: acquisition-level only, never assigned as per-window motion.
a=C[C.arm.eq('dynamic')].pivot(index=['viewer','film','seed'],columns='mode',values='mae').reset_index();a['gain']=a.time_only-a.utility
b=U[U.arm.eq('dynamic')&U.case.eq('clean')].groupby(['viewer','film'],as_index=False)[['weight','proxy','gate','mae']].mean()
A=b.merge(a.groupby(['viewer','film'],as_index=False).gain.mean(),on=['viewer','film'],validate='one_to_one').merge(Q,on=['viewer','film'],validate='one_to_one');assert len(A)==319
A.to_csv(OUT/'metrics/mriqc_join.csv',index=False)
assoc=[]
for metric in ['fd_mean','fd_perc','tsnr','dvars_std','dvars_nstd','dvars_vstd','aor','aqi','gcor']:
    if metric not in A:continue
    for signal in ['weight','proxy','gate','mae','gain']:
        vals=np.array([safe_corr(g[metric],g[signal],True) for _,g in A.groupby('viewer')]);vals=vals[np.isfinite(vals)]
        if len(vals)==0:continue
        boot=np.median(vals[np.random.default_rng(23800).integers(0,len(vals),(5000,len(vals)))],axis=1)
        assoc.append(dict(metric=metric,signal=signal,viewers=len(vals),median_rho=float(np.median(vals)),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
pd.DataFrame(assoc).to_csv(OUT/'metrics/mriqc_associations.csv',index=False);print(pd.DataFrame(assoc).to_string(index=False))
# Descriptive within-viewer motion ranks, same groups as prior audit.
A=A.sort_values(['viewer','fd_mean','film']);A['rank']=A.groupby('viewer').cumcount();A['motion']=np.select([A['rank']<3,A['rank']<7],['low','medium'],default='high')
A.groupby(['viewer','motion'])[['mae','gain','weight','fd_mean']].mean().groupby('motion').mean().to_csv(OUT/'metrics/motion_strata.csv')
# Reverify immutable inputs, then record a candidate freeze manifest (not external validation or deployment approval).
for path,h in SOURCE_HASHES.items():assert sha(Path(path))==h,path
freeze=dict(protocol_hash=VH,model='dynamic utility-only',outer_checkpoints=[dict(fold=f['id'],seed=seed,path=str(FITS['dynamic','outer',f['id'],seed][0]),sha256=FITS['dynamic','outer',f['id'],seed][1]['sha256']) for f in FOLDS for seed in SEEDS],utility_records=[dict(fold=f['id'],path=str(PHASE_A/'utility_records'/f'dynamic_{f["id"]}.json'),sha256=UTILS['dynamic',f['id']][1]) for f in FOLDS],scope='cross-validated development candidate; not one deployable final model; independent external validation pending')
json_new(OUT/'reports/recognition_freeze.json',freeze)
summary=dict(status='FINAL_RECOGNITION_VALIDATION_COMPLETE',protocol_hash=VH,checkpoints_verified=len(FITS),replay_records=len(replay),max_replay_difference=max(a['max_difference'] for a in replay),utility_rows=len(U),clean_rows=len(C),training_performed=False,reserved_values_opened=False,external_validation=False,freeze_sha256=sha(OUT/'reports/recognition_freeze.json'),scope=VCONFIG['scope'])
atomic_json(OUT/'reports/summary.json',summary);print(json.dumps(summary,indent=2))

