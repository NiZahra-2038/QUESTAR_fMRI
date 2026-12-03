# Source: QUESTAR_EmoFilm_v23_5_2_Dataset_Wide_Acquisition_Audit_executed.ipynb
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
OUT=Path(os.getenv('QUESTAR_V2352_OUT',str(ROOT/'QRS_fMRI_Colab_Results/v23_5_2_dataset_audit')))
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
CFG=dict(version='23.5.2',development=DEV,reserved=RES,lag_s=5.,window=15,lag_candidates=[3.,5.,7.],window_candidates=[10,15,20],max_windows=80,min_windows=16,remote=REMOTE,revisions=REVISIONS,scope='metadata only; no reserved label values; no training')
(OUT/'protocol.json').write_text(json.dumps(CFG,indent=2))
print('Local root:',EMO,'exists:',EMO.exists(),'Output:',OUT)


# %% Source cell 3
def api(url):
    headers={'User-Agent':'QUESTAR-dataset-audit','Accept':'application/vnd.github+json'}
    token=os.getenv('GITHUB_TOKEN')
    if token: headers['Authorization']='Bearer '+token
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=45) as r: return json.load(r)
PUBLIC=[]; REMOTE_STATUS=[]
for ds in PUB:
    if not REMOTE:
        REMOTE_STATUS.append(dict(dataset=ds,status='disabled'));continue
    try:
        base='https://api.github.com/repos/OpenNeuroDatasets/'+ds
        rev=REVISIONS.get(ds) or api(base)['default_branch']
        commit=api(base+'/commits/'+rev);sha=commit['sha'];tree_sha=commit['commit']['tree']['sha']
        tree=api(base+'/git/trees/'+tree_sha+'?recursive=1')
        for e in tree.get('tree',[]):
            if e['type']!='tree': PUBLIC.append(dict(dataset=ds,commit=sha,path=e['path'],git_type=e['type'],git_size=e.get('size'),git_mode=e.get('mode')))
        REMOTE_STATUS.append(dict(dataset=ds,commit=sha,status='partial_tree' if tree.get('truncated') else 'complete_tree',entries=len(tree.get('tree',[]))))
    except Exception as e:
        issue('public_inventory',ds,e);REMOTE_STATUS.append(dict(dataset=ds,status='unavailable',error=str(e)))
public=save('public_manifest.csv',PUBLIC,['dataset','commit','path','git_type','git_size','git_mode'])
print(save('public_status.csv',REMOTE_STATUS).to_string(index=False))


# %% Source cell 5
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


# %% Source cell 7
def classify(p):
    s=p.lower();name=Path(s).name
    if is_preproc(p): return 'mni_preprocessed_bold'
    if is_bold(p): return 'other_bold'
    if is_event(p): return 'scan_events'
    if 'mriqc' in s or re.search(r'(^|[_/])(fd|dvars|motion|confounds|realignment)([_./-]|$)',s):return 'quality_candidate'
    if 'physio' in name:return 'physiology'
    if name.startswith('annot_') and '_stim.' in name:return 'consensus_annotation_candidate'
    if re.search(r'beh|rating|validat|response|questionnaire|clip',s) and name.endswith(('.tsv','.tsv.gz','.csv','.json','.xlsx','.mat')):return 'behaviour_candidate'
    return 'other'
CAT=[]
for origin,df in [('local',local),('public',public)]:
    for p in df['path']:
        c=classify(p)
        if c!='other': CAT.append(dict(origin=origin,path=p,kind=c,viewer=bids(p).get('sub'),film=film_of(p)))
cat=save('candidate_inventory.csv',CAT,['origin','path','kind','viewer','film'])
print(cat.groupby(['origin','kind']).size().to_string())
beh=cat[cat['kind'].eq('behaviour_candidate')].copy();beh['review_status']='manual_label_provenance_and_clip_mapping_required'
beh.to_csv(OUT/'behaviour_candidates.csv',index=False)
q=cat[cat['kind'].eq('quality_candidate')].copy();q['review_status']='verify_metric_definition_and_run_mapping'
q.to_csv(OUT/'quality_candidates.csv',index=False)


# %% Source cell 9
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


# %% Source cell 11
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


# %% Source cell 13
eligible=runs[runs['status'].eq('header_timing_eligible')].copy()
counts=eligible.groupby(['viewer','film']).size().rename('eligible_runs').reset_index()
counts.to_csv(OUT/'viewer_film_counts.csv',index=False)
if len(counts): counts.pivot(index='viewer',columns='film',values='eligible_runs').fillna(0).astype(int).to_csv(OUT/'coverage_matrix.csv')
else: pd.DataFrame().to_csv(OUT/'coverage_matrix.csv')
prior_path=ROOT/'QRS_fMRI_Colab_Results/v23_5_expanded_participant_disjoint/audit/emofilm_matched_development_runs.csv'
prior=set()
try:
    old=pd.read_csv(prior_path,dtype=str);prior=set(zip(old['viewer'],old['film']))
except Exception as e:issue('prior_development',prior_path,e)
counts['prior_development_pair']=[(v,f) in prior for v,f in zip(counts['viewer'],counts['film'])]
counts['prior_development_viewer']=counts['viewer'].isin({v for v,f in prior}) if prior else 'unknown'
counts['film_category']=counts['film'].map(category)
counts['review_status']=np.where(counts['eligible_runs'].eq(1),'candidate_not_approved','repeated_acquisition_review')
counts.to_csv(OUT/'partition_candidates.csv',index=False)
print(counts.groupby(['film','film_category']).agg(viewers=('viewer','nunique'),eligible_runs=('eligible_runs','sum')).to_string())


# %% Source cell 15
schema=[]
for _,row in cat[(cat['origin']=='local') & cat['kind'].isin(['quality_candidate','behaviour_candidate'])].iterrows():
    p=row['path'];f=film_of(p); rec=dict(path=p,kind=row['kind'],film=f)
    try:
        if locked(p) or f is None:rec['status']='skipped_locked_or_unknown_film'
        elif p.endswith('.json'):
            data=json.loads((EMO/p).read_text());rec.update(status='schema_only',fields=json.dumps(list(data) if isinstance(data,dict) else []))
        elif p.endswith(('.tsv','.tsv.gz','.csv')):
            tab=pd.read_csv(EMO/p,sep=',' if p.endswith('.csv') else '\t',nrows=0);rec.update(status='schema_only',fields=json.dumps(list(tab.columns)))
        else:rec['status']='manual_format_review'
    except Exception as e:rec.update(status='review_required',error=str(e));issue('candidate_schema',p,e)
    schema.append(rec)
save('candidate_schema.csv',schema,['path','kind','film','status','fields','error'])


# %% Source cell 17
def coverage(df):
    z=df[df['kind'].isin(['mni_preprocessed_bold','other_bold']) & df['film'].notna()]
    return dict(viewers=int(z['viewer'].nunique()),films=int(z['film'].nunique()),paths=len(z))
summary=dict(status='AUDIT_COMPLETE_WITH_REVIEW' if ISSUES or not len(eligible) else 'HEADER_AUDIT_COMPLETE',public_inventory=REMOTE_STATUS,public_bold_path_coverage=coverage(cat[cat['origin'].eq('public')]),local_bold_path_coverage=coverage(cat[cat['origin'].eq('local')]),local_header_eligible_runs=len(eligible),local_eligible_viewers=int(eligible['viewer'].nunique()),local_eligible_films=int(eligible['film'].nunique()),local_eligible_viewer_film_pairs=len(counts),prior_development_pairs_loaded=len(prior),prior_development_pairs_header_eligible=sum((v,f) in prior for v,f in zip(counts['viewer'],counts['film'])),quality_candidate_paths=len(q),behaviour_candidate_paths=len(beh),issues=len(ISSUES),reserved_values_opened=False,training_performed=False,partition_approved=False,voxel_integrity_verified=False,individual_labels_verified=False)
save('issues.csv',ISSUES,['stage','path','error'])
(OUT/'dataset_audit_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2));print('Outputs:',OUT)

