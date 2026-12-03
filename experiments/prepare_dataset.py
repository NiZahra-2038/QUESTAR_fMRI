# Source: QUESTAR_EmoFilm_v23_5_3_Expanded_Data_Preparation_executed.ipynb
# Converted from executed notebook; cell outputs omitted. Run as a script.

# %% Source cell 1
import os, sys, json, re, hashlib, subprocess, importlib.util
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import urllib.request
if importlib.util.find_spec('nibabel') is None:
    subprocess.check_call([sys.executable,'-m','pip','install','nibabel'])
import nibabel as nib
# Set QRS_ROOT to the local artifact workspace before running.
ROOT=Path(os.getenv('QRS_ROOT',os.getcwd()))
EMO=Path(os.getenv('QRS_EMOFILM_ROOT',str(ROOT/'fMRI Research/Emo-FilM')))
OUT=Path(os.getenv('QUESTAR_V2353_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_5_3_expanded_preparation')))
OUT.mkdir(parents=True,exist_ok=True)
DEV=['BigBuckBunny','Chatter','LessonLearned','Sintel']
RES=['BetweenViewings','Spaceman','ToClaireFromSonny']
PUB=['ds004872','ds004892']
# Set False for offline/local-only audit. Optional fixed Git commit hashes for reproducibility.
REMOTE=True
REVISIONS={}
ISSUES=[]
def norm(x): return re.sub('[^a-z0-9]','',str(x).lower())
def bids(s): return dict(re.findall(r'(sub|ses|task|acq|run|space|desc|echo|rec|dir)-([A-Za-z0-9]+)',Path(s).name))
def save(name,rows,cols=None):
    df=pd.DataFrame(rows,columns=cols);df.to_csv(OUT/name,index=False);return df
def issue(stage,path,error): ISSUES.append(dict(stage=stage,path=str(path),error=str(error)))
def locked(s): return any(norm(f) in norm(s) for f in RES)
import itertools, tempfile, gzip, shutil, time
from collections import Counter
AUDIT=ROOT/'QRS_fMRI_Colab_Results/v23_5_2_dataset_audit'
assert EMO.is_dir() and AUDIT.is_dir(), (EMO,AUDIT)
for d in ['cache','audit','reports']: (OUT/d).mkdir(exist_ok=True)
CFG=dict(version='23.5.3',development=DEV,reserved=RES,grid=[4,4,3],lag_s=5.,window=15,lag_candidates=[3.,5.,7.],window_candidates=[10,15,20],max_windows=80,min_windows=16,affine_atol_mm=1e-4,chunk_volumes=16,split_seed=177,strict_finite=True,scope='preparation only; no training or reserved values')
LOCK=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()
(OUT/'protocol.json').write_text(json.dumps(dict(config=CFG,sha256=LOCK),indent=2))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def safe(p):
    p=Path(p); assert not p.is_absolute() and not locked(str(p)),p
    q=(EMO/p).resolve(); assert q.is_relative_to(EMO.resolve()),q
    return q
prior_audit=pd.read_csv(AUDIT/'acquisition_audit.csv',dtype=str,keep_default_na=False)
public=pd.read_csv(AUDIT/'public_manifest.csv',dtype=str,keep_default_na=False)
print('Source acquisition records',len(prior_audit),'protocol',LOCK)


# %% Source cell 3
LOCAL=[]
if EMO.exists():
    for p in EMO.rglob('*'):
        try:
            if p.is_file() or p.is_symlink(): LOCAL.append(dict(path=str(p.relative_to(EMO)),bytes=p.stat().st_size if p.is_file() else None,readable=p.is_file()))
        except OSError as e: issue('local_inventory',p,e)
else: issue('local_inventory',EMO,'missing root')
local=save('local_manifest.csv',LOCAL,['path','bytes','readable'])
paths=sorted(set(local['path'].tolist()+public['path'].tolist()))
film_map={norm(f):f for f in DEV+RES}
for p in paths:
    m=re.match(r'Annot_(.+)_stim\.(json|tsv(?:\.gz)?)$',Path(p).name,re.I)
    if m: film_map.setdefault(norm(m[1]),m[1])
# scan event names also reveal film candidates even if annotations are not downloaded
for p in paths:
    k=bids(p)
    if k.get('task','').lower()=='scan' and k.get('acq') and '_events.tsv' in p:
        film_map.setdefault(norm(k['acq']),k['acq'])
def film_of(p):
    k=bids(p); hits={film_map[norm(k[x])] for x in ('task','acq') if x in k and norm(k[x]) in film_map}
    return next(iter(hits)) if len(hits)==1 else None
def key_of(p):
    k=bids(p);f=film_of(p)
    return (k.get('sub',''),k.get('ses',''),f,k.get('run','')) if k.get('sub') and f else None
def is_bold(p): return Path(p).name.endswith(('_bold.nii.gz','_bold.nii'))
def is_preproc(p): return is_bold(p) and ('desc-preproc' in p or 'desc-ppres' in p) and 'mni' in Path(p).name.lower()
def is_event(p): return Path(p).name.endswith(('_events.tsv','_events.tsv.gz')) and bids(p).get('task','').lower()=='scan'
def category(f): return 'prior_development' if f in DEV else 'prior_reserved' if f in RES else 'expansion_candidate'
print('Local files:',len(local),'Discovered film candidates:',len(film_map))
print(sorted(film_map.values()))


# %% Source cell 4
ANN={}; annrows=[]
for f in sorted(film_map.values()):
    stem=norm('Annot_'+f+'_stim')
    matching=[p for p in local['path'] if norm(Path(p).name).startswith(stem)]
    js=[p for p in matching if p.endswith('.json')];ts=[p for p in matching if p.endswith(('.tsv','.tsv.gz'))]
    row=dict(film=f,category=category(f),json_count=len(js),tsv_count=len(ts))
    try:
        if category(f)=='prior_reserved': row['status']='locked_metadata_only'
        else:
            if len(js)!=1 or len(ts)!=1: raise ValueError('missing or ambiguous annotation pair')
            meta=json.loads((EMO/js[0]).read_text());cols=meta['Columns'];rate=float(meta['SamplingFrequency']);start=float(meta['StartTime'])
            a=pd.read_csv(EMO/ts[0],sep='\t',header=None); assert len(cols)==a.shape[1] and rate>0 and np.isfinite([rate,start]).all()
            y=pd.to_numeric(a.iloc[:,cols.index('IntenseEmotion')],errors='coerce').to_numpy(float)
            if len(y)<=30 or not np.isfinite(y).all():raise ValueError('invalid IntenseEmotion coverage')
            end=start+(len(y)-1)/rate;ANN[f]=(start,end)
            row.update(status='verified_schema_and_finite_coverage',samples=len(y),rate_hz=rate,start_s=start,end_s=end,columns=json.dumps(cols))
    except Exception as e:row.update(status='review_required',error=str(e));issue('annotation',f,e)
    annrows.append(row)
annotations=save('annotation_audit.csv',annrows);print(annotations.drop(columns=['columns'],errors='ignore').to_string(index=False))


# %% Source cell 5
scans=defaultdict(list);events=defaultdict(list); unmatched=[]
for p in local['path']:
    if is_preproc(p) or is_event(p):
        key=key_of(p)
        if key is None:unmatched.append(dict(path=p,reason='unknown or ambiguous film/subject'));continue
        (scans if is_preproc(p) else events)[key].append(p)
save('unmatched_paths.csv',unmatched,['path','reason'])
RUNS=[]
for key in sorted(set(scans)|set(events)):
    v,s,f,r=key;ss=scans[key];ee=events[key]
    row=dict(viewer=v,session=s,film=f,run=r,category=category(f),scan_count=len(ss),event_count=len(ee),scan_paths=json.dumps(ss),event_paths=json.dumps(ee))
    try:
        if category(f)=='prior_reserved': row['status']='locked_metadata_only'
        else:
            if len(ss)!=1 or not ee:raise ValueError('missing or ambiguous scan/event pair')
            timing=[]
            for e in ee:
                tab=pd.read_csv(EMO/e,sep='\t');filmrows=tab[tab['trial_type'].astype(str).str.strip().str.casefold().eq('film')]
                if len(filmrows)!=1:raise ValueError('expected exactly one film event')
                t=filmrows.iloc[0];timing.append((float(t['onset']),float(t['duration'])))
            z=np.array(timing);assert np.isfinite(z).all() and np.all(z[:,0]>=0) and np.all(z[:,1]>10)
            if np.ptp(z[:,0])>.01 or np.ptp(z[:,1])>.1:raise ValueError('conflicting event copies')
            onset,duration=z[0];img=nib.load(str(EMO/ss[0]));shape=img.shape
            if len(shape)!=4:raise ValueError('not 4D')
            unit=img.header.get_xyzt_units()[1];conv={'sec':1.,'msec':.001,'usec':.000001}
            if unit not in conv:raise ValueError('unverified NIfTI time unit: '+str(unit))
            tr=float(img.header.get_zooms()[3])*conv[unit]
            if not .4<=tr<=4:raise ValueError('unexpected TR')
            if min(shape[:3])<4 or not np.isfinite(img.affine).all():raise ValueError('invalid spatial grid')
            row.update(volumes=shape[3],tr_s=tr,time_unit=unit,onset_s=onset,duration_s=duration,scan_last_volume_s=(shape[3]-1)*tr,film_end_minus_scan_last_s=onset+duration-(shape[3]-1)*tr,scan_path=ss[0],event_path=ee[0],spatial_shape=str(shape[:3]))
            if f not in ANN:raise ValueError('annotation coverage unverified')
            start,end=ANN[f];shifts=[int(round((lag-5.)/tr)) for lag in CFG['lag_candidates']]
            anchors=np.arange(max(CFG['window_candidates'])-1+max(0,-min(shifts)),shape[3]-max(0,max(shifts)))
            t=anchors*tr-onset-5.;valid=(t>=max(0.,start))&(t<=min(end,duration));t=t[valid]
            row.update(common_windows_uncapped=len(t),common_windows_capped=min(len(t),80),target_start_s=float(t[0]) if len(t) else None,target_end_s=float(t[-1]) if len(t) else None)
            if len(t)<16:raise ValueError('fewer than 16 common targets')
            row['status']='header_timing_eligible'
    except Exception as e:row.update(status='review_required',error=str(e));issue('acquisition',key,e)
    RUNS.append(row)
runs=save('acquisition_audit.csv',RUNS) if RUNS else save('acquisition_audit.csv',[],['viewer','session','film','run','category','status'])
print(runs.groupby(['category','status']).size().to_string())


# %% Source cell 6
K=['viewer','session','film','run']
old=prior_audit[K+['status']].rename(columns={'status':'previous_status'})
review=old.merge(runs[K+['status','error']] if 'error' in runs else runs[K+['status']],on=K,how='outer',validate='one_to_one')
review.to_csv(OUT/'audit/header_recheck.csv',index=False)
flagged=review[review['previous_status'].eq('review_required')]
flagged.to_csv(OUT/'audit/previous_flagged_resolution.csv',index=False)
print(flagged.to_string(index=False))
eligible=runs[runs['status'].eq('header_timing_eligible')].copy()
assert len(eligible)>0 and not eligible['film'].isin(RES).any()
# Retain every unambiguous acquisition but block repeated viewer/film pairs from candidate split.
print('Eligible',len(eligible),'repeat pairs',int(eligible.duplicated(['viewer','film'],False).sum()))


# %% Source cell 8
def block_slices(shape,grid):
    axes=[np.array_split(np.arange(d),g) for d,g in zip(shape,grid)]
    return [tuple(slice(int(a[0]),int(a[-1])+1) for a in parts) for parts in itertools.product(*axes)]
def extract_checked(img,chunk=16):
    shape=img.shape; out=np.empty((shape[3],48),np.float32); bad=0; zeros=0; mins=np.inf; maxs=-np.inf
    slices=block_slices(shape[:3],CFG['grid'])
    for st in range(0,shape[3],chunk):
        en=min(st+chunk,shape[3]); data=np.asarray(img.dataobj[...,st:en],dtype=np.float32)
        finite=np.isfinite(data); bad+=int(data.size-finite.sum()); zeros+=int((data==0).sum())
        if finite.any(): mins=min(mins,float(data[finite].min()));maxs=max(maxs,float(data[finite].max()))
        for j,sl in enumerate(slices):
            block=data[sl+(slice(None),)]; mask=np.isfinite(block);den=mask.sum(axis=(0,1,2));num=np.where(mask,block,0).sum(axis=(0,1,2),dtype=np.float64)
            out[st:en,j]=np.divide(num,den,out=np.full(en-st,np.nan),where=den>0)
    return out,dict(nonfinite_voxels=bad,zero_voxels=zeros,total_voxels=int(np.prod(shape)),voxel_min=mins,voxel_max=maxs)
reference=eligible[eligible['film'].isin(DEV)].sort_values(K).iloc[0]
refimg=nib.load(str(safe(reference['scan_path'])))
REF_SHAPE=tuple(refimg.shape[:3]);REF_AFFINE=refimg.affine.copy()
assert np.isfinite(REF_AFFINE).all() and abs(np.linalg.det(REF_AFFINE[:3,:3]))>1e-8
(OUT/'audit/spatial_reference.json').write_text(json.dumps(dict(path=reference['scan_path'],shape=REF_SHAPE,affine=REF_AFFINE.tolist(),orientation=nib.aff2axcodes(REF_AFFINE)),indent=2))
print('Spatial reference',REF_SHAPE,nib.aff2axcodes(REF_AFFINE))
# Synthetic numerical equivalence to legacy extraction.
rng=np.random.default_rng(7); sample=rng.normal(size=(9,11,8,19)).astype(np.float32)
class Proxy:
    shape=sample.shape;dataobj=sample
z,_=extract_checked(Proxy(),4)
expected=np.stack([sample[sl+(slice(None),)].sum(axis=(0,1,2),dtype=np.float64)/np.prod(sample[sl+(slice(None),)].shape[:3]) for sl in block_slices(sample.shape[:3],CFG['grid'])],axis=1).astype(np.float32)
np.testing.assert_allclose(z,expected,rtol=1e-6,atol=1e-7)
print('[PASS] synthetic feature extraction')


# %% Source cell 10
ANNOT={}; ANN_HASH={}
for f in sorted(set(eligible['film'])):
    assert f not in RES
    stem=norm('Annot_'+f+'_stim'); match=[p for p in local['path'] if norm(Path(p).name).startswith(stem)]
    js=[p for p in match if p.endswith('.json')];ts=[p for p in match if p.endswith(('.tsv','.tsv.gz'))]
    assert len(js)==len(ts)==1,(f,js,ts)
    meta=json.loads(safe(js[0]).read_text()); tab=pd.read_csv(safe(ts[0]),sep='\t',header=None)
    y=pd.to_numeric(tab.iloc[:,meta['Columns'].index('IntenseEmotion')],errors='raise').to_numpy(float)
    tt=float(meta['StartTime'])+np.arange(len(y))/float(meta['SamplingFrequency'])
    assert np.isfinite(y).all() and np.all(np.diff(tt)>0)
    ANNOT[f]=(tt,y);ANN_HASH[f]=[sha(safe(js[0])),sha(safe(ts[0]))]
def anchors_for(n,tr,onset,duration,film):
    tt,yy=ANNOT[film]; shifts={lag:int(round((lag-5.)/tr)) for lag in CFG['lag_candidates']}
    anchor=np.arange(max(CFG['window_candidates'])-1+max(0,-min(shifts.values())),n-max(0,max(shifts.values())))
    t=anchor*tr-onset-5.;valid=(t>=max(0.,tt[0]))&(t<=min(tt[-1],duration));anchor=anchor[valid];t=t[valid]
    assert len(t)>=CFG['min_windows']
    y=np.interp(t,tt,yy).astype(np.float32)
    idx=np.unique(np.linspace(0,len(t)-1,80).astype(int)) if len(t)>80 else np.arange(len(t))
    return anchor,t.astype(np.float32),y,idx


# %% Source cell 12
MAN=[]
for i,(_,r) in enumerate(eligible.sort_values(K).iterrows(),1):
    row={k:str(r[k]) for k in K};row['scan_path']=r['scan_path'];row['event_path']=r['event_path'];row['status']='review_required'
    try:
        p=safe(r['scan_path']); event=safe(r['event_path']); tr=float(r['tr_s']);on=float(r['onset_s']);dur=float(r['duration_s']);f=r['film']
        img=nib.load(str(p));row.update(shape=str(img.shape),orientation=''.join(nib.aff2axcodes(img.affine)),affine_max_delta=float(np.max(np.abs(img.affine-REF_AFFINE))))
        spatial=tuple(img.shape[:3])==REF_SHAPE and np.allclose(img.affine,REF_AFFINE,atol=CFG['affine_atol_mm'],rtol=0)
        row['spatial_match']=bool(spatial); row['source_sha256']=sha(p)
        key=hashlib.sha256(json.dumps([LOCK,row['source_sha256'],sha(event),ANN_HASH[f],REF_AFFINE.tolist(),REF_SHAPE,tr,on,dur],sort_keys=True).encode()).hexdigest()
        dest=OUT/'cache'/f'{key}.npz'; meta=dest.with_suffix('.json')
        if dest.exists() and meta.exists():
            record=json.loads(meta.read_text());assert record['cache_sha256']==sha(dest),'cache hash mismatch; remove only this derived cache to rebuild'
            row.update(record);row['cache_reused']=True
        else:
            with tempfile.TemporaryDirectory(prefix='questar2353_') as tmp:
                if str(p).endswith('.gz'):
                    raw=Path(tmp)/'scan.nii'
                    with gzip.open(p,'rb') as src,open(raw,'wb') as dst:shutil.copyfileobj(src,dst,8*1024*1024)
                    scan=nib.load(str(raw),mmap=True)
                else:scan=img
                grid,stats=extract_checked(scan,CFG['chunk_volumes'])
            row.update(stats); assert stats['nonfinite_voxels']==0 and np.isfinite(grid).all(),'nonfinite voxel or grid'
            assert stats['voxel_max']>stats['voxel_min'],'constant whole acquisition'
            assert spatial,'spatial reference mismatch; no resampling performed'
            assert len(grid)==int(r['volumes'])
            anchor,t,y,idx=anchors_for(len(grid),tr,on,dur,f)
            tmpfile=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmpfile,grid=grid,anchor=anchor,target_seconds=t,y=y,compat_indices=idx,tr=tr,onset=on,duration=dur)
            os.replace(tmpfile,dest)
            record=dict(**stats,status='verified',cache_path=str(dest),cache_sha256=sha(dest),full_windows=len(anchor),compat_windows=len(idx),grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),tr_s=tr,onset_s=on,duration_s=dur)
            meta.write_text(json.dumps(record,indent=2));row.update(record);row['cache_reused']=False
        assert spatial and row['status']=='verified'
    except Exception as e:
        row['status']='review_required';row['error']=repr(e);issue('voxel_preparation',row['scan_path'],e)
    MAN.append(row)
    pd.DataFrame(MAN).to_csv(OUT/'audit/feature_manifest.csv',index=False)
    print(f"[{i}/{len(eligible)}] {row['viewer']} {row['film']} {row['status']} {row.get('error','')}",flush=True)
verified=pd.DataFrame(MAN); verified=verified[verified['status'].eq('verified')].copy()
assert len(verified)>0,'No verified acquisitions; inspect feature_manifest.csv'


# %% Source cell 14
V176=Path(os.getenv('QRS_V176_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v17_6_continued_existing_datasets')))
prior_file=ROOT/'QRS_fMRI_Colab_Results/v23_5_expanded_participant_disjoint/audit/emofilm_matched_development_runs.csv'
prior=pd.read_csv(prior_file,dtype=str,keep_default_na=False); prior_pairs=set(zip(prior['viewer'],prior['film']))
legacy=[]
for _,r in verified.iterrows():
    if (r['viewer'],r['film']) not in prior_pairs:continue
    p=EMO/r['scan_path'];st=p.stat();key=hashlib.sha256(f'{p}|{st.st_size}|{st.st_mtime_ns}|v176|{CFG["grid"]}'.encode()).hexdigest()[:16]
    old=V176/'cache'/f'film_{key}.npz';rec={k:r[k] for k in K}
    try:
        if not old.exists():rec['status']='legacy_cache_missing'
        else:
            with np.load(old,allow_pickle=False) as x,np.load(r['cache_path'],allow_pickle=False) as z:
                a=x['grid'].astype(np.float32);b=z['grid'];assert a.shape==b.shape
                rec['max_abs_delta']=float(np.max(np.abs(a-b)));rec['status']='match' if np.allclose(a,b,rtol=1e-6,atol=1e-6) else 'mismatch'
    except Exception as e:rec.update(status='review_required',error=repr(e))
    legacy.append(rec)
legacy_df=save('legacy_grid_replay.csv',legacy);print(legacy_df['status'].value_counts() if len(legacy_df) else 'No prior pairs verified')


# %% Source cell 16
pub=public[public['dataset'].eq('ds004892')].copy();pub['basename']=pub['path'].map(lambda p:Path(p).name)
by_name=pub.groupby('basename')['path'].agg(list).to_dict();Q=[];B=[]
verified_keys={tuple(str(r[k]) for k in K) for _,r in verified.iterrows()}
for p in local['path']:
    name=Path(p).name; low=name.lower(); matches=by_name.get(name,[])
    if len(matches)!=1:continue
    official=matches[0];s=official.lower();f=film_of(official);k=bids(official)
    quality='mriqc' in s or bool(re.search(r'(^|[_/])(fd|dvars|motion|confounds|realignment)([_./-]|$)',s))
    behaviour=bool(re.search(r'(^|/)(beh)(/|$)|task-(validat|rating|beh)',s)) and not quality
    if not (quality or behaviour) or not low.endswith(('.json','.tsv','.tsv.gz','.csv')):continue
    row=dict(local_path=p,public_path=official,viewer=k.get('sub',''),session=k.get('ses',''),film=f,run=k.get('run',''),status='review_required')
    dest=Q if quality else B
    if locked(p) or locked(official) or f is None or f in RES:
        row['status']='locked_or_unknown_film_metadata_only';dest.append(row);continue
    try:
        path=safe(p);row['sha256']=sha(path)
        if low.endswith('.json'):
            obj=json.loads(path.read_text());fields=list(obj) if isinstance(obj,dict) else []
            row['fields']=json.dumps(fields);row['status']='schema_candidate'
            if quality and isinstance(obj,dict):
                metrics={key:float(val) for key,val in obj.items() if re.search(r'(^fd|dvars|motion)',key,re.I) and isinstance(val,(int,float)) and np.isfinite(val)}
                row['scalar_quality_candidates']=json.dumps(metrics);row['status']='acquisition_scalar_candidate' if metrics else 'schema_candidate'
        else:
            df=pd.read_csv(path,sep=',' if low.endswith('.csv') else '\t');row['rows']=len(df);row['fields']=json.dumps(list(df.columns));row['status']='schema_candidate'
            if quality:
                cols=[c for c in df if re.search(r'framewise_displacement|dvars|^fd$',c,re.I)];row['metric_columns']=json.dumps(cols)
                row['status']='temporal_alignment_review_required' if cols else 'schema_candidate'
            else:
                row['rating_columns']=json.dumps([c for c in df if re.search(r'emotion|rating|valence|arousal|intens',c,re.I)])
                row['clip_columns']=json.dumps([c for c in df if re.search(r'clip|stimulus|onset|duration|trial',c,re.I)])
                row['status']='clip_mapping_and_label_review_required'
        row['exact_verified_run_key']=tuple([row['viewer'],row['session'],row['film'],row['run']]) in verified_keys
    except Exception as e:row['error']=repr(e)
    dest.append(row)
q=save('quality_provenance.csv',Q);beh=save('behaviour_provenance.csv',B)
print('Quality candidates',len(q),'behaviour candidates',len(beh));print(q['status'].value_counts() if len(q) else 'No verified provenance candidates');print(beh['status'].value_counts() if len(beh) else 'No verified provenance candidates')
# No confirmed FD-to-window mapping or individual target mapping is claimed.


# %% Source cell 18
v=verified[~verified.duplicated(['viewer','film'],keep=False)].copy()
viewers=sorted(v['viewer'].unique());films=sorted(v['film'].unique());rng=np.random.default_rng(CFG['split_seed'])
vs=list(rng.permutation(viewers)); fs=list(rng.permutation(films))
# Fixed proposed counts when full 29 x 11 coverage is available; proportional fallback is explicit.
nv=len(vs);nf=len(fs);assert nv>=3 and nf>=3
nvt=5 if nv>=15 else max(1,nv//5);nvv=nvt
nft=3 if nf>=8 else 1;nfv=2 if nf>=6 else 1
vr={x:('evaluation' if i<nvt else 'validation' if i<nvt+nvv else 'train') for i,x in enumerate(vs)}
fr={x:('evaluation' if i<nft else 'validation' if i<nft+nfv else 'train') for i,x in enumerate(fs)}
v['viewer_role']=v['viewer'].map(vr);v['film_role']=v['film'].map(fr)
v['candidate_role']=np.where(v['viewer_role'].eq(v['film_role']),v['viewer_role'],'unused_cross_role')
v['prior_development_pair']=[(a,b) in prior_pairs for a,b in zip(v['viewer'],v['film'])];v['prior_development_viewer']=v['viewer'].isin({x for x,_ in prior_pairs});v['prior_development_film']=v['film'].isin(DEV);v['other_historical_exposure']='not_audited'
v.to_csv(OUT/'audit/partition_candidate.csv',index=False)
for axis in ['viewer','film']:
    sets=[set(v.loc[v['candidate_role'].eq(role),axis]) for role in ['train','validation','evaluation']];assert all(not (x&y) for x,y in itertools.combinations(sets,2))
print(v.groupby('candidate_role').agg(acquisitions=('viewer','size'),viewers=('viewer','nunique'),films=('film','nunique'),compat_windows=('compat_windows','sum'),full_windows=('full_windows','sum')).to_string())
print('Candidate only; prior exposure and coverage require review.')


# %% Source cell 20
save('issues.csv',ISSUES,['stage','path','error'])
verified.groupby(['viewer','film']).size().unstack(fill_value=0).to_csv(OUT/'coverage_matrix_verified.csv')
summary=dict(status='PREPARATION_COMPLETE_WITH_REVIEW',header_eligible=len(eligible),verified_acquisitions=len(verified),failed_preparation=len(eligible)-len(verified),verified_viewers=int(verified['viewer'].nunique()),verified_films=int(verified['film'].nunique()),full_windows=int(verified['full_windows'].sum()),compat_windows=int(verified['compat_windows'].sum()),previous_flagged=len(flagged),previous_flagged_now_header_eligible=int(flagged['status'].eq('header_timing_eligible').sum()),legacy_replay=legacy_df['status'].value_counts().to_dict() if len(legacy_df) else {},quality_candidates=len(q),behaviour_candidates=len(beh),prior_pairs_verified=sum((x,y) in prior_pairs for x,y in set(zip(verified['viewer'],verified['film']))),candidate_partition=v['candidate_role'].value_counts().to_dict(),reserved_values_opened=False,training_performed=False,partition_approved=False,individual_labels_verified=False,per_volume_quality_alignment_verified=False,protocol_hash=LOCK)
(OUT/'reports/dataset_preparation_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('Output:',OUT)

