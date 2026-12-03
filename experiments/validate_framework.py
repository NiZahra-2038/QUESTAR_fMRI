# Source: QUESTAR_EmoFilm_v25_0_End_to_End_Framework_Validation_executed.ipynb
# Converted from executed notebook; cell outputs omitted. Run as a script.

# %% Source cell 1
import sys,subprocess,importlib.util
if importlib.util.find_spec('pqcrypto') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','pqcrypto==0.4.0'])
from pqcrypto.kem import ml_kem_768
from pqcrypto.sign import ml_dsa_65
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
import secrets,struct,socket,io,base64,importlib.metadata
pk,sk=ml_kem_768.generate_keypair(); ct,ss=ml_kem_768.encrypt(pk); assert ml_kem_768.decrypt(sk,ct)==ss
pk,sk=ml_dsa_65.generate_keypair(); sig=ml_dsa_65.sign(sk,b'QUESTAR API test'); assert ml_dsa_65.verify(pk,b'QUESTAR API test',sig)
del pk,sk,ct,ss,sig
print('PQ library API self-test passed',importlib.metadata.version('pqcrypto'))

# %% Source cell 2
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
RESULTS=ROOT/'QRS_fMRI_Colab_Results'
PHASE_A=Path(os.getenv('QUESTAR_V2372_OUT',str(RESULTS/'v23_7_2_matched_retraining')))
VALID=Path(os.getenv('QUESTAR_V238_OUT',str(RESULTS/'v23_8_final_recognition_validation')))
OUT=Path(os.getenv('QUESTAR_V250_OUT',str(RESULTS/'v25_0_end_to_end_validation')))
V24=Path(os.getenv('QUESTAR_V240_OUT',str(RESULTS/'v24_0_authenticated_secure_recognition')))
for prev in (SOURCE,PHASE_A,VALID,V24):
    assert prev.is_dir() and not OUT.resolve().is_relative_to(prev.resolve()) and not prev.resolve().is_relative_to(OUT.resolve())
for d in ('audit','metrics','reports','logs'): (OUT/d).mkdir(parents=True,exist_ok=True)
DEVICE=torch.device('cpu') # same CPU backend in both processes for exact replay
THREADS=1;torch.set_num_threads(THREADS)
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

# %% Source cell 3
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

# %% Source cell 4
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

# %% Source cell 5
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

# %% Source cell 6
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
WG=np.array([0.,.1,.25,.5,.75,1.]); UCFG=dict(utility_features=['baseline','residual','abs_residual','residual_squared','baseline_times_residual','time_z','time_z2','time_sin1','time_cos1','time_sin2','time_cos2'],utility_clip=5.,utility_ridge_alpha=.01)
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



# %% Source cell 8
def normalize(x,q,ck):
    return ((x-ck['mean'])/ck['std']).astype(np.float32),(q/ck['qs']).astype(np.float32)


def infer(m,ck,x,t,est):
    q=np.abs(np.diff(x,axis=1)).mean((1,2)); z,q=normalize(x,q,dict(mean=ck['mean'].numpy(),std=ck['std'].numpy(),qs=ck['qs']))
    rs=[]
    with torch.inference_mode():
        for i in range(0,len(t),512):
            r,_=m(*[torch.as_tensor(a[i:i+512],dtype=torch.float32,device=DEVICE) for a in (z,t,q)]);rs.append(r.cpu().numpy())
    r=np.concatenate(rs)*ck['scale'];b=t@ck['coef'].numpy()+ck['intercept'];w,_=utility_weights(t,b,r,est)
    assert np.isfinite(r).all() and np.isfinite(b).all()
    return b,r,w


# %% Source cell 9
# Pin the exact uploaded final validation identity; fail closed on any mismatch.
EXPECTED_FREEZE='384fcbfc929b31d648358d486b3c352500e1398627d9d1fea499f62c66078ade'
EXPECTED_VH='6191dcf612ff463545a9fc3fbe9ada113a1fb3610eb6414dcac95c8e7a888927'
fp=VALID/'reports/recognition_freeze.json'; summary=json.loads((VALID/'reports/summary.json').read_text()); freeze=json.loads(fp.read_text())
assert sha(fp)==summary['freeze_sha256']==EXPECTED_FREEZE
assert freeze['protocol_hash']==summary['protocol_hash']==EXPECTED_VH
assert summary['status']=='FINAL_RECOGNITION_VALIDATION_COMPLETE' and summary['checkpoints_verified']==600 and summary['replay_records']==5742 and summary['max_replay_difference']<=2e-5
assert not summary['training_performed'] and not summary['reserved_values_opened'] and freeze['model']=='dynamic utility-only'
SEEDS=[1930,1947,2903]; fold_ids={f['id'] for f in FOLDS}
CP={(a['fold'],a['seed']):a for a in freeze['outer_checkpoints']}; UT={a['fold']:a for a in freeze['utility_records']}
assert len(freeze['outer_checkpoints'])==len(CP)==60 and set(CP)==set(itertools.product(fold_ids,SEEDS))
assert len(freeze['utility_records'])==len(UT)==20 and set(UT)==fold_ids
# Original path names are pinned; environment relocation uses verified basenames.
for a in CP.values():
    a['local_path']=str(PHASE_A/'models'/Path(a['path']).name); assert sha(Path(a['local_path']))==a['sha256']
for a in UT.values():
    a['local_path']=str(PHASE_A/'utility_records'/Path(a['path']).name); assert sha(Path(a['local_path']))==a['sha256']
# Validate source and historical Phase A protocol, including all partition roles.
pa=json.loads((PHASE_A/'audit/protocol.json').read_text()); assert digest(pa['config'])==pa['sha256'] and pa['config']['source_hash']==SOURCE_CFG_HASH
for f in FOLDS:
    for role in ('train','validation','evaluation'):
        assert pa['config']['outer'][f['id']][role]==[list(k) for k in sorted((r['viewer'],r['film']) for r in rows_for(f,role))]
print('Verified 60 frozen checkpoints, 20 utility records and crossed partitions')

old24=json.loads((V24/'reports/summary.json').read_text())
old24protocol=json.loads((V24/'audit/protocol.json').read_text())
assert digest(old24protocol['config'])==old24protocol['sha256']==old24['protocol_hash']=='af00727cb96956353b09504f767ed1a19677c7066dd343233e16802ae2c60d13'
assert old24['status']=='AUTHENTICATED_SECURE_RECOGNITION_COMPLETE' and old24['freeze_sha256']==EXPECTED_FREEZE
assert old24['accepted_clean']==120 and old24['rejected_adversarial']==420 and old24['max_secure_prediction_difference']==0
print('v24.0 protocol and completion verified')

# %% Source cell 10
MODEL_SOURCE="from torch import nn\nfrom torch.utils.data import TensorDataset,DataLoader\nfrom torch.autograd import Function\n\nclass QUESTARSparseProxy(nn.Module):\n def __init__(self):\n  super().__init__();self.proj=nn.Linear(48,48);self.pos=nn.Parameter(torch.zeros(1,15,48));self.cls=nn.Parameter(torch.zeros(1,1,48))\n  self.att=nn.MultiheadAttention(48,4,batch_first=True);self.norm=nn.LayerNorm(48)\n  self.ff=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,48));self.ffnorm=nn.LayerNorm(48)\n  self.pool=nn.MultiheadAttention(48,4,batch_first=True);self.poolnorm=nn.LayerNorm(48)\n  self.head=nn.Sequential(nn.Linear(55,64),nn.GELU(),nn.Linear(64,1))\n  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)\n  j=torch.arange(15);self.register_buffer('mask',(j[:,None]-j[None,:]).abs()>2,persistent=False)\n def forward(self,x,t,q,domain=False):\n  # Proxy-based quality gate; do not call it verified artifact rejection.\n  z=(self.proj(x)+self.pos)*(1-0.5*torch.sigmoid((q-1)*2)).view(-1,1,1)\n  u,_=self.att(z,z,z,attn_mask=self.mask,need_weights=False)\n  z=self.norm(z+u);z=self.ffnorm(z+self.ff(z))\n  h,_=self.pool(self.cls.expand(len(z),-1,-1),z,z,need_weights=False)\n  h=self.poolnorm(self.cls.expand(len(z),-1,-1)+h).squeeze(1)\n  return self.head(torch.cat((h,t),-1)).squeeze(-1),None\ndef normalize(x,q,ck):\n    return ((x-ck['mean'])/ck['std']).astype(np.float32),(q/ck['qs']).astype(np.float32)\n\n\nWG=np.array([0.,.1,.25,.5,.75,1.]); UCFG=dict(utility_features=['baseline','residual','abs_residual','residual_squared','baseline_times_residual','time_z','time_z2','time_sin1','time_cos1','time_sin2','time_cos2'],utility_clip=5.,utility_ridge_alpha=.01)\ndef utility_features(t,b,r):\n    t=np.asarray(t,dtype=np.float64); b=np.asarray(b,dtype=np.float64);r=np.asarray(r,dtype=np.float64)\n    X=np.column_stack([b,r,np.abs(r),r*r,b*r,t[:,1:]])\n    assert X.shape==(len(r),len(UCFG['utility_features'])) and np.isfinite(X).all()\n    return X\n\ndef gain_targets(y,b,r):\n    y,b,r=map(lambda a:np.asarray(a,dtype=np.float64),(y,b,r))\n    return np.abs(y-b)[:,None]-np.abs(y[:,None]-(b[:,None]+r[:,None]*WG[None,1:]))\n\ndef utility_weights(t,b,r,est):\n    X=utility_features(t,b,r)\n    Z=np.clip((X-np.asarray(est['mean']))/np.asarray(est['scale']),-UCFG['utility_clip'],UCFG['utility_clip'])\n    pred=Z@np.asarray(est['coef']).T+np.asarray(est['intercept'])\n    bounds=np.abs(r)[:,None]*WG[None,1:]\n    pred=np.column_stack([np.zeros(len(r)),np.clip(pred,-bounds,bounds)])\n    ix=np.argmax(pred,axis=1)\n    w=WG[ix];best=pred[np.arange(len(r)),ix]\n    assert np.isfinite(best).all() and (best>=0).all() and ((w>=0)&(w<=1)).all()\n    return w,best\n\n\ndef infer(m,ck,x,t,est):\n    q=np.abs(np.diff(x,axis=1)).mean((1,2)); z,q=normalize(x,q,dict(mean=ck['mean'].numpy(),std=ck['std'].numpy(),qs=ck['qs']))\n    rs=[]\n    with torch.inference_mode():\n        for i in range(0,len(t),512):\n            r,_=m(*[torch.as_tensor(a[i:i+512],dtype=torch.float32,device=DEVICE) for a in (z,t,q)]);rs.append(r.cpu().numpy())\n    r=np.concatenate(rs)*ck['scale'];b=t@ck['coef'].numpy()+ck['intercept'];w,_=utility_weights(t,b,r,est)\n    assert np.isfinite(r).all() and np.isfinite(b).all()\n    return b,r,w\n"

# %% Source cell 11
SHARED_SOURCE="\nimport json,hashlib,struct,socket,secrets,io,time,base64\nimport numpy as np\nfrom pqcrypto.kem import ml_kem_768\nfrom pqcrypto.sign import ml_dsa_65\nfrom cryptography.hazmat.primitives.ciphers.aead import AESGCM\nfrom cryptography.hazmat.primitives.kdf.hkdf import HKDF\nfrom cryptography.hazmat.primitives import hashes\nMAX_FRAME=16*1024*1024\n\ndef canonical(a): return json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False).encode()\ndef hx(b): return hashlib.sha256(b).hexdigest()\ndef enc(b): return base64.b64encode(b).decode('ascii')\ndef dec(s): return base64.b64decode(s,validate=True)\ndef exact(s,n):\n    b=bytearray()\n    while len(b)<n:\n        c=s.recv(n-len(b))\n        if not c: raise EOFError('closed transport')\n        b.extend(c)\n    return bytes(b)\ndef send(s,obj):\n    b=canonical(obj); assert 0<len(b)<=MAX_FRAME\n    s.sendall(struct.pack('!I',len(b))+b); return len(b)+4\ndef receive(s):\n    n=struct.unpack('!I',exact(s,4))[0]\n    if not 0<n<=MAX_FRAME: raise ValueError('frame length')\n    return json.loads(exact(s,n)),n+4\ndef verify(pk,msg,sig):\n    try: return bool(ml_dsa_65.verify(pk,msg,sig))\n    except Exception: return False\ndef derive(ss,hello,kem):\n    material=HKDF(algorithm=hashes.SHA256(),length=64,salt=bytes.fromhex(hx(canonical(hello))),info=b'QUESTAR-v25.0/session/'+bytes.fromhex(hx(kem))).derive(ss)\n    return material[:32],material[32:]\ndef signed_bytes(p): return b'QUESTAR-v25.0/envelope/'+canonical({k:p[k] for k in ('header','nonce','ciphertext')})\ndef resign(p,sk):\n    p=dict(p);p['signature']=enc(ml_dsa_65.sign(sk,signed_bytes(p)));return p\ndef seal(key,sk,header,plain):\n    nonce=secrets.token_bytes(12); ciphertext=AESGCM(key).encrypt(nonce,plain,canonical(header))\n    return resign(dict(header=header,nonce=enc(nonce),ciphertext=enc(ciphertext)),sk)\ndef open_packet(p,key,pk,expected):\n    if not isinstance(p,dict) or set(p)!={'header','nonce','ciphertext','signature'}: raise ValueError('schema')\n    if not verify(pk,signed_bytes(p),dec(p['signature'])): raise ValueError('signature')\n    if p['header']!=expected: raise ValueError('context_or_replay')\n    try: return AESGCM(key).decrypt(dec(p['nonce']),dec(p['ciphertext']),canonical(expected))\n    except Exception as e: raise ValueError('aead') from e\n\ndef encode_input(x,t):\n    x=np.ascontiguousarray(x,dtype='<f4');t=np.ascontiguousarray(t,dtype='<f8')\n    assert x.shape==(len(t),15,48) and t.shape==(len(x),7) and 0<len(x)<=2400\n    return struct.pack('!I',len(x))+x.tobytes()+t.tobytes()\ndef decode_input(b):\n    if len(b)<4: raise ValueError('input_schema')\n    n=struct.unpack('!I',b[:4])[0]; k=4+n*15*48*4\n    if not 0<n<=2400 or len(b)!=k+n*7*8: raise ValueError('input_schema')\n    x=np.frombuffer(b[4:k],dtype='<f4').reshape(n,15,48).copy();t=np.frombuffer(b[k:],dtype='<f8').reshape(n,7).copy()\n    if not np.isfinite(x).all() or not np.isfinite(t).all(): raise ValueError('input_schema')\n    return x,t\ndef encode_output(y): return np.ascontiguousarray(y,dtype='<f8').tobytes()\ndef req_header(ctx,seq): return dict(ctx, direction='request',seq=seq)\ndef resp_header(ctx,seq,request): return dict(ctx,direction='response',seq=seq,request_sha256=hx(canonical(request)))\n"
WORKER_SOURCE="\nimport sys,os\nfrom pathlib import Path\nimport torch\nDEVICE=torch.device('cpu');torch.set_num_threads(1)\nconfig=json.loads(sys.argv[1]);listener=socket.socket(fileno=int(sys.argv[2]));listener.settimeout(180);s,_=listener.accept();listener.close();s.settimeout(180)\nctx=config['context']; sender_pk=dec(config['sender_pk'])\n# Manifest-bound identities are supplied through the trusted local process launcher.\nfor name in ('checkpoint','utility'):\n    if hx(Path(config[name]).read_bytes())!=ctx[name+'_sha256']:raise RuntimeError('artifact hash')\nck=torch.load(config['checkpoint'],map_location='cpu',weights_only=True)\nassert ck['fit_id']==config['fit_id'] and ck['protocol_hash']==config['phase_a_hash']\nest=json.loads(Path(config['utility']).read_text())['estimator'];m=QUESTARSparseProxy().to(DEVICE);m.load_state_dict(ck['state']);m.eval()\nrpk,rsk=ml_dsa_65.generate_keypair(); kpk,ksk=ml_kem_768.generate_keypair()\nprint(enc(rpk),flush=True) # trusted bootstrap channel, not the untrusted data channel\nhello=dict(context=ctx,kem_pk=enc(kpk),sender_pk_sha256=hx(sender_pk),receiver_pk_sha256=hx(rpk))\nsend(s,dict(hello=hello,signature=enc(ml_dsa_65.sign(rsk,b'QUESTAR-v25.0/hello/'+canonical(hello)))))\nkeymsg,_=receive(s);kem=dec(keymsg['kem']);assert verify(sender_pk,b'QUESTAR-v25.0/kem/'+canonical(hello)+kem,dec(keymsg['signature']))\nreqkey,respkey=derive(ml_kem_768.decrypt(ksk,kem),hello,kem)\nseq=0;inference_calls=0\nfor trial in range(config['requests']):\n    try:\n        p,_=receive(s)\n    except (ValueError,EOFError,UnicodeError) as e:\n        send(s,dict(status='rejected'))\n        print(json.dumps(dict(status='rejected',reason='frame',inference_calls=inference_calls)),flush=True)\n        break\n    start=time.perf_counter()\n    try:\n        plain=open_packet(p,reqkey,sender_pk,req_header(ctx,seq)); x,t=decode_input(plain)\n        inference_calls+=1\n        b,r,w=infer(m,ck,x,t,est);y=b+w*r\n        output=encode_output(y); assert np.isfinite(y).all()\n        response=seal(respkey,rsk,resp_header(ctx,seq,p),output); seq+=1\n        send(s,dict(status='accepted',packet=response))\n        print(json.dumps(dict(status='accepted',inference_calls=inference_calls,receiver_ms=(time.perf_counter()-start)*1000,input_hash=hx(plain),output_hash=hx(output))),flush=True)\n    except (ValueError,KeyError,TypeError) as e:\n        # Generic wire rejection; trusted audit pipe carries diagnostic, never secret keys.\n        send(s,dict(status='rejected'))\n        print(json.dumps(dict(status='rejected',reason=str(e),inference_calls=inference_calls)),flush=True)\ns.close()\n"
exec(SHARED_SOURCE)

# %% Source cell 12
# Freeze the security evaluation protocol. Fresh ephemeral keys on every session.
import tempfile,copy,platform
CASES=['bad_signature','wrong_signer','ciphertext_signed','aad_signed','wrong_context','invalid_input','replay']
SCFG=dict(validation_source_sha256="4131726fc376c104060c7489853edfc5236de7cf915fe03552663b87ac57bb4d",version='25.0',freeze_sha256=EXPECTED_FREEZE,validation_protocol=EXPECTED_VH,source_hash=SOURCE_CFG_HASH,phase_a_hash=pa['sha256'],model_source_sha256=hx(MODEL_SOURCE.encode()),transport_source_sha256=hx((SHARED_SOURCE+WORKER_SOURCE).encode()),suite='ML-KEM-768/HKDF-SHA256/AES-256-GCM/ML-DSA-65',transport='TCP IPv4 loopback; trusted launcher and stdout bootstrap',seeds=SEEDS,cases=CASES,clean_repeats=2,previous_security_hash=old24['protocol_hash'],corruption_levels=ROB['levels'],corruption_seed=51001,corruption_mapping="v23.8 global acquisition index times 100003; fold seed1930 training scale",restart_identity="same sender signing identity, fresh receiver identity and KEM/session keys",restart_cases=['cross_session_replay','oversized_frame','truncated_frame'],backend='CPU single thread both processes',scope='retrospective crossed-fold evaluation; no external validation; no production security claim',versions={k:importlib.metadata.version(k) for k in ('pqcrypto','cryptography','torch','numpy')})
SH=digest(SCFG); protocol_path=OUT/'audit/protocol.json'; obj=dict(config=SCFG,sha256=SH)
if protocol_path.exists(): assert json.loads(protocol_path.read_text())==obj,'Existing protocol differs; choose a new output directory'
else: atomic_json(protocol_path,obj)
print('Security protocol',SH)
# Test binary codec and AEAD/signature envelope before opening any receiver.
x=np.zeros((2,15,48),np.float32);t=np.ones((2,7),np.float64); xx,tt=decode_input(encode_input(x,t)); assert np.array_equal(x,xx) and np.array_equal(t,tt)
for bad in (b'',encode_input(x,t)[:-1]):
    try: decode_input(bad);raise AssertionError('invalid input accepted')
    except ValueError: pass
pk,sk=ml_dsa_65.generate_keypair();key=secrets.token_bytes(32);h={'test':1};p=seal(key,sk,h,b'test');assert open_packet(p,key,pk,h)==b'test'
try: open_packet(p,key,pk,{'test':2});raise AssertionError('wrong context accepted')
except ValueError: pass
del pk,sk,key,p
print('Codec and authenticated envelope tests passed')

# %% Source cell 13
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


ACQ_INDEX={(r['film'],r['viewer']):i for i,r in enumerate(SEQ)}
CORRUPTIONS=[f'{k}:{v}' for k,levels in ROB['levels'].items() for v in levels]
def profile_crypto(raw,head,fold,seed):
    records=[]
    def timed(name,fn):
        start=time.perf_counter_ns();v=fn();records.append(dict(fold=fold,seed=seed,operation=name,ms=(time.perf_counter_ns()-start)/1e6,raw_bytes=len(raw)));return v
    for rep in range(3):
        kp,ks=timed('kem_keygen',ml_kem_768.generate_keypair);ct,ss=timed('kem_encapsulate',lambda:ml_kem_768.encrypt(kp));assert timed('kem_decapsulate',lambda:ml_kem_768.decrypt(ks,ct))==ss
        pk,sk=timed('signature_keygen',ml_dsa_65.generate_keypair)
        key=timed('hkdf',lambda:HKDF(algorithm=hashes.SHA256(),length=32,salt=b'profile',info=b'v25-profile').derive(ss))
        nonce=secrets.token_bytes(12);aad=canonical(head);cipher=timed('aes_gcm_encrypt',lambda:AESGCM(key).encrypt(nonce,raw,aad));assert timed('aes_gcm_decrypt',lambda:AESGCM(key).decrypt(nonce,cipher,aad))==raw
        body=timed('base64_json_encode',lambda:canonical(dict(header=head,nonce=enc(nonce),ciphertext=enc(cipher))))
        sig=timed('ml_dsa_sign',lambda:ml_dsa_65.sign(sk,body));assert timed('ml_dsa_verify',lambda:ml_dsa_65.verify(pk,body,sig))
        assert timed('base64_json_decode',lambda:dec(json.loads(body)['ciphertext']))==cipher
        records.append(dict(fold=fold,seed=seed,operation='serialized_body_bytes',ms=None,raw_bytes=len(raw),bytes=len(body)))
    return records


# %% Source cell 14
# One process-separated session per outer fold and seed. All 319 evaluation acquisitions are covered.
def flip_b64(a):
    v=bytearray(dec(a));v[0]^=1;return enc(v)

def session(f,seed,worker_path,restart=False,old_packet=None,frame_case=None,sender_identity=None):
    fid=f['id'];rows=rows_for(f,'evaluation'); x,y,t,_=flat_pack(rows)
    cp,ut=CP[fid,seed],UT[fid]; ck=torch.load(cp['local_path'],map_location='cpu',weights_only=True)
    fit_id=f'dynamic_outer_{fid}_{seed}';assert ck['fit_id']==fit_id and ck['protocol_hash']==pa['sha256']
    ref=torch.load(CP[fid,1930]['local_path'],map_location='cpu',weights_only=True) if not restart else ck
    urec=json.loads(Path(ut['local_path']).read_text());assert urec['protocol_hash']==pa['sha256']
    m=QUESTARSparseProxy().to(DEVICE);m.load_state_dict(ck['state']);m.eval(); est=urec['estimator']
    start=time.perf_counter();b,r,w=infer(m,ck,x,t,est);baseline=b+w*r;plain_ms=(time.perf_counter()-start)*1000
    # Compare plain inference to historical MAE before secure transfer.
    er=json.loads((PHASE_A/'eval_records'/f'dynamic_{fid}_{seed}.json').read_text());saved={(a['viewer'],a['film']):a for a in er['rows']}
    assert er['protocol_hash']==pa['sha256'] and er['utility_hash']==ut['sha256']
    at=0;replay=[]
    for a in rows:
        j=at+len(a['y']);old=saved[a['viewer'],a['film']];err=max(abs(float(np.mean(abs(y[at:j]-baseline[at:j])))-old['utility']),abs(float(w[at:j].mean())-old['weight']))
        assert err<=2e-5,(fid,seed,err)
        replay.append(dict(fold=fid,seed=seed,viewer=a['viewer'],film=a['film'],max_difference=err));at=j
    assert at==len(y)
    ctx=dict(version='25.0',protocol=SH,freeze=EXPECTED_FREEZE,session=secrets.token_hex(32),fold=fid,seed=seed,checkpoint_sha256=cp['sha256'],utility_sha256=ut['sha256'])
    spk,ssk=sender_identity if sender_identity is not None else ml_dsa_65.generate_keypair();_,wrong_sk=ml_dsa_65.generate_keypair();raw=encode_input(x,t);basebytes=encode_output(baseline)
    z=socket.socket(socket.AF_INET,socket.SOCK_STREAM);z.bind(('127.0.0.1',0));z.listen(1);addr=z.getsockname();a=socket.socket(socket.AF_INET,socket.SOCK_STREAM);a.settimeout(180);a.connect(addr)
    cfg=dict(context=ctx,sender_pk=enc(spk),checkpoint=cp['local_path'],utility=ut['local_path'],fit_id=fit_id,phase_a_hash=pa['sha256'],requests=(3 if restart else 2+len(CASES)+len(CORRUPTIONS)))
    log=OUT/'logs'/f'{fid}_{seed}_{int(restart)}.stderr.txt'; records=[];profiles=[]
    with log.open('w') as err:
        proc=subprocess.Popen([sys.executable,str(worker_path),json.dumps(cfg),str(z.fileno())],pass_fds=(z.fileno(),),stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1);z.close()
        try:
            import select
            def line():
                # stdout bootstrap/audit is trusted; timeout protects against hung child.
                # TextIO buffering is safe here: one line emitted per request/response.
                if not select.select([proc.stdout],[],[],180)[0]:raise TimeoutError('receiver audit timeout')
                v=proc.stdout.readline();assert v,'receiver stopped; inspect '+str(log);return v
            start=time.perf_counter();rpk=dec(line().strip());hm,hbytes=receive(a);hello=hm['hello']
            assert hello['context']==ctx and hello['sender_pk_sha256']==hx(spk) and hello['receiver_pk_sha256']==hx(rpk)
            assert verify(rpk,b'QUESTAR-v25.0/hello/'+canonical(hello),dec(hm['signature']))
            bad=copy.deepcopy(hello);bad['kem_pk']=flip_b64(bad['kem_pk']);assert not verify(rpk,b'QUESTAR-v25.0/hello/'+canonical(bad),dec(hm['signature']))
            kem,ss=ml_kem_768.encrypt(dec(hello['kem_pk']));kb=send(a,dict(kem=enc(kem),signature=enc(ml_dsa_65.sign(ssk,b'QUESTAR-v25.0/kem/'+canonical(hello)+kem))))
            reqkey,respkey=derive(ss,hello,kem);handshake_ms=(time.perf_counter()-start)*1000
            seq=0;calls=0;previous=None
            if not restart:
                profiles.extend(profile_crypto(raw,head=req_header(ctx,0),fold=fid,seed=seed))
            for case in (['cross_session_replay','clean',frame_case] if restart else ['clean']+CASES+CORRUPTIONS+['clean']):
                start=time.perf_counter();head=req_header(ctx,seq)
                if case in ('oversized_frame','truncated_frame'):
                    if case=='oversized_frame': a.sendall(struct.pack('!I',MAX_FRAME+1))
                    else: a.sendall(struct.pack('!I',100)+b'{}');a.shutdown(socket.SHUT_WR)
                    reply,rx=receive(a);audit=json.loads(line());assert reply=={'status':'rejected'} and audit['reason']=='frame' and audit['inference_calls']==calls
                    records.append(dict(fold=fid,seed=seed,case=case,status='rejected',restart=restart,reason='frame',windows=0));continue
                current_raw=raw;current_base=baseline;current_bytes=basebytes;current_plain_ms=plain_ms
                if case in CORRUPTIONS:
                    kind,level=case.split(':');level=float(level)
                    xx=[]
                    for row in rows:
                        rr=raw_index[(row['film'],row['viewer'])]
                        sd=51001+ACQ_INDEX[(row['film'],row['viewer'])]*100003
                        gg=perturb(rr['grid'],ref['mean'].numpy(),ref['std'].numpy(),kind,level,sd)
                        wwin,tt,yy=windows_from_grid(rr,gg);np.testing.assert_array_equal(tt,row['time']);np.testing.assert_array_equal(yy,row['y']);xx.append(wwin)
                    xc=np.concatenate(xx);current_raw=encode_input(xc,t)
                    st=time.perf_counter();bb,rrr,ww=infer(m,ck,xc,t,est);current_base=bb+ww*rrr;current_plain_ms=(time.perf_counter()-st)*1000;current_bytes=encode_output(current_base)
                start=time.perf_counter();packet=seal(reqkey,ssk,head,current_raw)
                if case=='cross_session_replay':packet=old_packet
                if case=='bad_signature':packet['signature']=flip_b64(packet['signature'])
                elif case=='wrong_signer':packet=resign(packet,wrong_sk)
                elif case=='ciphertext_signed':packet['ciphertext']=flip_b64(packet['ciphertext']);packet=resign(packet,ssk)
                elif case=='aad_signed':
                    # Encrypt with wrong AAD but retain the expected authenticated outer header.
                    nonce=secrets.token_bytes(12);packet['nonce']=enc(nonce);packet['ciphertext']=enc(AESGCM(reqkey).encrypt(nonce,raw,canonical(dict(head,seq=seq+1))));packet=resign(packet,ssk)
                elif case=='wrong_context':packet=seal(reqkey,ssk,dict(head,fold='wrong_fold'),raw)
                elif case=='invalid_input':packet=seal(reqkey,ssk,head,raw[:-1])
                elif case=='replay':packet=previous
                tx=send(a,packet);reply,rx=receive(a);audit=json.loads(line());elapsed=(time.perf_counter()-start)*1000
                assert reply['status']==audit['status']
                rec=dict(fold=fid,seed=seed,case=case,status=reply['status'],windows=len(y),request_bytes=tx,response_bytes=rx,handshake_bytes=hbytes+kb,handshake_ms=handshake_ms,roundtrip_ms=elapsed,plain_inference_ms=plain_ms,receiver_ms=audit.get('receiver_ms'),max_prediction_difference=None,exact_prediction_bytes=False,reason=audit.get('reason',''))
                if case=='clean' or case in CORRUPTIONS:
                    assert reply['status']=='accepted';resp=reply['packet'];out=open_packet(resp,respkey,rpk,resp_header(ctx,seq,packet))
                    assert len(out)==len(current_bytes);pred=np.frombuffer(out,dtype='<f8');delta=float(np.max(abs(pred-current_base)))
                    assert out==current_bytes and audit['output_hash']==hx(current_bytes) and audit['input_hash']==hx(current_raw),(fid,seed,delta)
                    rec['authenticated_roundtrip_ms']=(time.perf_counter()-start)*1000
                    # Receiver response tamper and replay/context checks on the sender side.
                    altered=copy.deepcopy(resp);altered['ciphertext']=flip_b64(altered['ciphertext'])
                    for test,expected in ((altered,resp_header(ctx,seq,packet)),(resp,resp_header(ctx,seq+1,packet))):
                        try: open_packet(test,respkey,rpk,expected);raise AssertionError('invalid response accepted')
                        except ValueError: pass
                    rec.update(max_prediction_difference=delta,exact_prediction_bytes=True,raw_input_bytes=len(current_raw),raw_output_bytes=len(current_bytes),plain_inference_ms=current_plain_ms,mae=float(np.mean(abs(y-pred))));seq+=1;calls+=1;previous=packet
                else:
                    assert reply=={'status':'rejected'},(case,reply)
                    expected={'cross_session_replay':'context_or_replay','bad_signature':'signature','wrong_signer':'signature','ciphertext_signed':'aead','aad_signed':'aead','wrong_context':'context_or_replay','invalid_input':'input_schema','replay':'context_or_replay'}[case]
                    assert audit['reason']==expected,(case,audit)
                assert audit['inference_calls']==calls,(case,audit)
                rec['restart']=restart;records.append(rec)
            assert proc.wait(timeout=180)==0,log
        finally:
            a.close()
            if proc.poll() is None:proc.kill();proc.wait()
    return records,replay,previous,profiles,(spk,ssk)


# %% Source cell 15
trials=[];replays=[];profiles=[]
with tempfile.TemporaryDirectory(prefix='questar_v25_') as tmp:
    worker_path=Path(tmp)/'receiver.py';worker_path.write_text(SHARED_SOURCE+'\n'+MODEL_SOURCE+'\n'+WORKER_SOURCE)
    for f in FOLDS:
        for seed in SEEDS:
            a,b,old,p,identity=session(f,seed,worker_path);trials.extend(a);replays.extend(b);profiles.extend(p)
            frame='oversized_frame' if SEEDS.index(seed)%2==0 else 'truncated_frame'
            a2,_,_,_,_=session(f,seed,worker_path,restart=True,old_packet=old,frame_case=frame,sender_identity=identity);del identity,old;trials.extend(a2)
            pd.DataFrame(trials).to_csv(OUT/'metrics/transfer_trials.csv',index=False)
            pd.DataFrame(replays).to_csv(OUT/'audit/plain_replay.csv',index=False)
            pd.DataFrame(profiles).to_csv(OUT/'metrics/crypto_profile.csv',index=False)
            print(f['id'],seed,'primary and restart complete',flush=True)


# %% Source cell 16
D=pd.DataFrame(trials);R=pd.DataFrame(replays);P=pd.DataFrame(profiles)
clean=D[D.case.eq('clean')];cor=D[D.case.isin(CORRUPTIONS)];bad=D[~D.case.isin(['clean']+CORRUPTIONS)]
assert len(clean)==180 and len(cor)==960 and len(bad)==540 and len(R)==957
assert clean.status.eq('accepted').all() and cor.status.eq('accepted').all() and bad.status.eq('rejected').all()
accepted=pd.concat([clean,cor]);assert accepted.exact_prediction_bytes.all() and accepted.max_prediction_difference.eq(0).all()
assert not R.duplicated(['viewer','film','seed']).any() and R.max_difference.max()<=2e-5
for a in list(CP.values())+list(UT.values()): assert sha(Path(a['local_path']))==a['sha256']
assert sha(fp)==EXPECTED_FREEZE
D.groupby(['case','status']).size().rename('trials').reset_index().to_csv(OUT/'metrics/case_summary.csv',index=False)
accepted=accepted.copy();accepted['request_expansion_bytes']=accepted.request_bytes-accepted.raw_input_bytes;accepted['response_expansion_bytes']=accepted.response_bytes-accepted.raw_output_bytes
cols=['authenticated_roundtrip_ms','roundtrip_ms','plain_inference_ms','receiver_ms','request_bytes','response_bytes','raw_input_bytes','raw_output_bytes','request_expansion_bytes','response_expansion_bytes','handshake_ms','handshake_bytes']
S=accepted.groupby('case')[cols].median();S.to_csv(OUT/'metrics/latency_and_bytes.csv');print(S.to_string())
Q=P.dropna(subset=['ms']).groupby('operation').ms.agg(['count','median','mean','min','max']);Q.to_csv(OUT/'metrics/crypto_profile_summary.csv');print(Q.to_string())
# Fold-batch descriptive MAE; weighted by windows, not participant-balanced.
rob=[]
for case,g in accepted.groupby('case'):
    rob.append(dict(case=case,transfers=len(g),windows=int(g.windows.sum()),window_weighted_mae=float(np.average(g.mae,weights=g.windows)),max_difference=float(g.max_prediction_difference.max())))
pd.DataFrame(rob).to_csv(OUT/'metrics/secure_corruption_summary.csv',index=False);print(pd.DataFrame(rob).to_string(index=False))
files=[p for d in ['audit','metrics'] for p in (OUT/d).glob('*') if p.is_file()]
freeze25=dict(protocol_hash=SH,recognition_freeze_sha256=EXPECTED_FREEZE,v24_protocol_hash=old24['protocol_hash'],artifacts={str(p.relative_to(OUT)):sha(p) for p in sorted(files)},scope=SCFG['scope'])
atomic_json(OUT/'reports/integrated_freeze.json',freeze25)
report=dict(status='END_TO_END_FRAMEWORK_VALIDATION_COMPLETE',protocol_hash=SH,freeze_sha256=EXPECTED_FREEZE,integrated_freeze_sha256=sha(OUT/'reports/integrated_freeze.json'),sessions=120,accepted_clean=len(clean),accepted_corrupted=len(cor),rejected_adversarial=len(bad),exact_secure_prediction_windows=int(accepted.windows.sum()),max_secure_prediction_difference=float(accepted.max_prediction_difference.max()),plain_replay_records=len(R),max_historical_replay_difference=float(R.max_difference.max()),training_performed=False,reserved_values_opened=False,external_validation=False,scope='TCP loopback, trusted local bootstrap, fresh session keys after receiver restart; not remote deployment or persistent replay ledger')
atomic_json(OUT/'reports/summary.json',report);print(json.dumps(report,indent=2))

