"""Read-only source audit, conservative lineage quarantine and virtual manifests."""
import copy
import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets

def fingerprint(path):
    with Image.open(path) as src:
        orientation=src.getexif().get(274,1);im=ImageOps.exif_transpose(src).convert('L');w,h=im.size
        small=np.asarray(im.resize((32,32)),dtype=np.float32)
    hashes=[]
    for flip in [False,True]:
        base=np.fliplr(small) if flip else small
        for k in range(4):
            d=cv2.dct(np.ascontiguousarray(np.rot90(base,k)))[:8,:8].flatten()
            bits=d>np.median(d[1:]);value=0
            for b in bits:value=(value<<1)|int(b)
            hashes.append(value)
    return dict(path=str(Path(path).resolve()),sha256=sha(path),width=w,height=h,exif_orientation=orientation,phash_variants=hashes)

def preflight():
    for p in [REPORT,CONFIG,RUNS,DERIVED]:p.mkdir(parents=True,exist_ok=True)
    if not (REPORT/'protected_files.json').exists():
        old=read_json(V2/'protected_files.json')['hashes']
        assert all(Path(p).exists() and sha(p)==h for p,h in old.items()),'V2 protection failed'
        paths=set(old)
        for base in ['scripts/skin_multicondition_v1','scripts/skin_multicondition_v2','configs/skin_multicondition_v1','configs/skin_multicondition_v2','reports/skin_multicondition_v1','reports/skin_multicondition_v2','models/candidates/skin_multicondition_v1_rr1','models/candidates/skin_multicondition_v2']:
            paths.update(str(p.resolve()) for p in (ROOT/base).rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix not in ['.log','.tmp'])
        paths.update(str((ROOT/p).resolve()) for p in ['acne04v2/Acne04-v2_annotations.json','datasets/phase1_acne_detection/manifest.json','data_raw/MEMI-DS.zip',str(PLAN.relative_to(ROOT))])
        write_json(REPORT/'protected_files.json',dict(at=now(),hashes={p:sha(p) for p in sorted(paths)}))
    protected_check()
    import psutil,torch,ultralytics
    own={os.getpid()}|{p.pid for p in psutil.Process().parents()}
    jobs=[dict(pid=p.pid,cmd=p.info['cmdline']) for p in psutil.process_iter(['name','cmdline']) if 'python' in (p.info['name'] or '').lower() and p.pid not in own and any('skin_multicondition' in s and '.prepare' not in s for s in (p.info['cmdline'] or []))]
    assert not jobs, f'Existing research job: {jobs}'
    write_json(REPORT/'preflight.json',dict(at=now(),plan_sha256=sha(PLAN),storage=storage_gate(),gpu=command(['nvidia-smi','--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu','--format=csv,noheader']),jobs=jobs,python=__import__('sys').version,torch=torch.__version__,ultralytics=ultralytics.__version__,rr_junction_target=str((DATA/'recall_recovery_v1').resolve()),git_status=command(['git','status','--short']),active_serving_changed=False))
    task(0,'DONE','preflight.json; protected_files.json')

def prepare_memi():
    target=DERIVED/'memi_source';target.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'data_raw/MEMI-DS.zip') as z:
        assert z.testzip() is None
        for entry in z.infolist():
            path=(target/entry.filename).resolve()
            assert path.is_relative_to(target.resolve()) and not Path(entry.filename).is_absolute()
            assert ((entry.external_attr>>16)&0o170000)!=0o120000,'ZIP symlink'
            if entry.is_dir():path.mkdir(parents=True,exist_ok=True);continue
            path.parent.mkdir(parents=True,exist_ok=True)
            content=z.read(entry)
            if path.exists():assert path.read_bytes()==content
            else:path.write_bytes(content)
    images=sorted(target.rglob('*.jpg'));masks={p.stem:p for p in target.rglob('*.png')}
    assert len(images)==len(masks)==131
    rows=[]
    for p in images:
        mask=masks[p.stem]
        with Image.open(p) as im: dims=im.size
        a=np.array(Image.open(mask));values=np.unique(a).tolist()
        assert (a.shape[1],a.shape[0])==dims
        binary=(a.max(axis=2) if a.ndim==3 else a)>0
        n,lab,stats,_=cv2.connectedComponentsWithStats(binary.astype('uint8'),8)
        comps=[dict(box=[int(x),int(y),int(x+w),int(y+h)],pixels=int(area)) for x,y,w,h,area in stats[1:]]
        rows.append(dict(id=p.stem,source=str(p),mask=str(mask),width=dims[0],height=dims[1],image_sha256=sha(p),mask_sha256=sha(mask),source_category=p.parent.name if p.parent!=target else 'root',group_id=re.sub(r'_[FLR]$','',p.stem),group_identity='inferred_filename_not_verified_patient',mask_values=values,empty=not binary.any(),components=comps,mask_fraction=float(binary.mean())))
    jsonl(REPORT/'memi_pairs.jsonl',rows)
    return rows

def audit():
    task(2,'IN_PROGRESS','Preparing hashes and source inventory')
    memi=prepare_memi()
    phase=read_json(ROOT/'datasets/phase1_acne_detection/manifest.json');old=read_json(ROOT/'reports/dataset_audit_2026-11-04/image_fingerprints.json')
    # Read all existing clinical/source partitions, including historical evaluated sets.
    lineage=read_jsonl(ROOT/'datasets/selfie_v1/lineage.jsonl')
    protected_paths={str((ROOT/r['path']).resolve()) for r in lineage if r['role'] not in ['train'] or r.get('quarantined')}
    protected_sha={r['sha256'] for r in lineage if r['role'] not in ['train'] or r.get('quarantined')}
    for r in phase['images']:
        if r['split']!='train':protected_sha.add(r['sha256'])
    canon=read_jsonl(DATA/'manifest.jsonl')
    for r in canon:
        if r['split']!='train':protected_sha.add(r['sha256']);protected_paths.add(str(Path(r['source_path']).resolve()))
    screened=read_json(ROOT/'datasets/detectdataskin2_screened/annotations.coco.json')
    protected_paths.update(str((ROOT/'data_raw/detectdataskin2'/r['file_name']).resolve()) for r in screened['images'])
    old_by_path={str((ROOT/r['path']).resolve()):r for r in old}
    paths=set(old_by_path)|{str((ROOT/r['path']).resolve()) for r in lineage if Path(ROOT/r['path']).is_file()}
    kaggle=ROOT/'data_raw/kagglehub/datasets/tiswan14/acne-dataset-image/versions/1/AcneDataset'
    kp=sorted(kaggle.rglob('*.jpg'));paths.update(str(p.resolve()) for p in kp);paths.update(r['source'] for r in memi)
    task(3,'IN_PROGRESS',f'Fingerprinting {len(paths)} existing source images; no GPU')
    cachepath=REPORT/'fingerprints.json';cache={r['path']:r for r in read_json(cachepath)} if cachepath.exists() else {}
    def get(p):
        if p in cache and sha(p)==cache[p]['sha256']:return cache[p]
        return fingerprint(p)
    with ThreadPoolExecutor(max_workers=4) as pool:fprints=list(pool.map(get,sorted(paths)))
    write_json(cachepath,fprints);by_path={r['path']:r for r in fprints};by_sha=defaultdict(list)
    for f in fprints:by_sha[f['sha256']].append(f)
    # Both SHA and orientation-invariant pHash are recomputed now, not blindly trusted from old reports.
    refs=[f for f in fprints if f['path'] in protected_paths or f['sha256'] in protected_sha]
    candidates=[(str((ROOT/'raw/ACNE04_images'/r['file_name']).resolve()),'ACNE04',r) for r in phase['images'] if r['split']=='train']
    candidates += [(r['source'],'MEMI',r) for r in memi]
    overlaps=[];quarantine=[]
    for path,source,r in candidates:
        f=by_path[path];hits=[]
        for ref in refs:
            distance=min((f['phash_variants'][0]^v).bit_count() for v in ref['phash_variants'])
            exact=f['sha256']==ref['sha256'];same_name=Path(path).stem.lower()==Path(ref['path']).stem.lower()
            if exact or distance<=4 or same_name:
                why='sha256' if exact else 'original_name' if same_name else 'phash_rotations_flips_le4'
                overlaps.append(dict(candidate=path,source=source,reference=ref['path'],reason=why,distance=distance,protected=True));hits.append(ref['path'])
        if hits:quarantine.append(dict(path=path,source=source,reason='potential_overlap_protected_holdout',matches=len(hits)))
    # Group all byte-identical and original-source-name versions across old datasets (for audit only).
    for digest,group in by_sha.items():
        if len(group)>1:
            for f in group[1:]:overlaps.append(dict(candidate=f['path'],source='all_sources',reference=group[0]['path'],reason='sha256',distance=0,protected=f in refs or group[0] in refs))
    write_csv(REPORT/'overlap_groups.csv',overlaps,['candidate','source','reference','reason','distance','protected'])
    write_csv(REPORT/'quarantine.csv',quarantine,['path','source','reason','matches']);quarantined={r['path'] for r in quarantine}
    # Keep source groups together for prospective MEMI splits. Merge near duplicates before split.
    parent={r['group_id']:r['group_id'] for r in memi}
    def root(g):
        while parent[g]!=g:g=parent[g]
        return g
    for i,a in enumerate(memi):
        fa=by_path[a['source']]
        for b in memi[:i]:
            fb=by_path[b['source']]
            if min((fa['phash_variants'][0]^v).bit_count() for v in fb['phash_variants'])<=4:parent[root(a['group_id'])]=root(b['group_id'])
    groups=defaultdict(list)
    for r in memi:groups[root(r['group_id'])].append(r)
    buckets=defaultdict(list)
    for g,rs in groups.items():buckets['+'.join(sorted(set(r['source_category'] for r in rs)))].append(g)
    rng=random.Random(2026);splits={}
    for cat,gs in sorted(buckets.items()):
        gs=sorted(gs);rng.shuffle(gs);nt=max(1,round(len(gs)*.7));nv=round(len(gs)*.15)
        for i,g in enumerate(gs):splits[g]='train' if i<nt else 'val' if i<nt+nv else 'test'
    for g,rs in groups.items():
        blocked=any(r['source'] in quarantined for r in rs)
        for r in rs:r.update(group_id=g,split='quarantine' if blocked else splits[g])
    jsonl(REPORT/'memi_pairs.jsonl',memi)
    # Display only train/val images. Future MEMI test imagery is not inspected for selection.
    chosen=[]
    for cat in sorted({r['source_category'] for r in memi}):
        eligible=sorted([r for r in memi if r['source_category']==cat and r['split'] in ['train','val']],key=lambda r:r['id'])
        chosen.extend(eligible[:3])
    qa=REPORT/'qa';qa.mkdir(exist_ok=True)
    contact=Image.new('RGB',(900,330*max(1,(len(chosen)+2)//3)),(30,30,30))
    for i,r in enumerate(chosen):
        im=Image.open(r['source']).convert('RGB');mask=Image.open(r['mask']).convert('L');overlay=Image.new('RGB',im.size,'red');im=Image.composite(Image.blend(im,overlay,.4),im,mask)
        d=ImageDraw.Draw(im)
        for c in r['components']:d.rectangle(c['box'],outline='lime',width=4)
        im.thumbnail((300,290));x=(i%3)*300;y=(i//3)*330;contact.paste(im,(x,y));ImageDraw.Draw(contact).text((x+4,y+295),f"{r['id']} {r['source_category']} cc={len(r['components'])}",fill='white')
    contact.save(qa/'memi_conversion.png')
    write_json(REPORT/'memi_preparation.json',dict(pairs=len(memi),categories=dict(Counter(r['source_category'] for r in memi)),splits=dict(Counter(r['split'] for r in memi)),groups=len(groups),empty_masks=sum(r['empty'] for r in memi),conversion_rule='All nonzero foreground pixels; 8-connected components; enclosing xyxy boxes; no size filtering. Draft only; ontology review required.',train_status='PENDING_VISUAL_ONTOLOGY_REVIEW',test_opened_for_model_evaluation=False,zip_sha256=sha(ROOT/'data_raw/MEMI-DS.zip')))
    # ACNE04: rebuild from original circles, cross-check frozen prepared YOLO labels.
    raw=read_json(ROOT/'acne04v2/Acne04-v2_annotations.json');ann=defaultdict(list)
    for a in raw['annotations']:ann[a['image_id']].append(a)
    arows=[];geometry=[]
    for r in phase['images']:
        if r['split']!='train':continue
        path=str((ROOT/'raw/ACNE04_images'/r['file_name']).resolve());f=by_path[path]
        assert f['sha256']==r['sha256'] and f['exif_orientation']==1
        assert (f['width'],f['height'])==(r['width'],r['height'])
        if path in quarantined:continue
        labels=[];w,h=r['width'],r['height']
        for a in ann[r['image_id']]:
            x,y=a['coordinates'];radius=a['radius'];box=[max(0,x-radius),max(0,y-radius),min(w,x+radius),min(h,y+radius)]
            assert radius>0 and box[2]>box[0] and box[3]>box[1]
            labels.append(dict(annotation_id=a['id'],class_id=0,tile_box=box,source_center=[x,y],source_radius=radius))
        lp=ROOT/'datasets/phase1_acne_detection/labels/train'/f"{Path(r['file_name']).stem}.txt"
        assert sha(lp)==r['label_sha256'];loaded=np.loadtxt(lp,ndmin=2);ours=np.array([[(a['tile_box'][0]+a['tile_box'][2])/2/w,(a['tile_box'][1]+a['tile_box'][3])/2/h,(a['tile_box'][2]-a['tile_box'][0])/w,(a['tile_box'][3]-a['tile_box'][1])/h] for a in labels])
        assert loaded.shape[0]==len(labels) and np.allclose(loaded[:,1:],ours,atol=1e-7)
        arows.append(dict(id='a04_'+str(r['image_id']),kind='full',tile_size=0,parent_image_id=r['image_id'],source=path,source_sha256=f['sha256'],window=[0,0,w,h],annotations=labels,split='train',source_group=Path(path).stem))
        geometry.append(dict(id=r['image_id'],exif_orientation=f['exif_orientation'],box_count=len(labels),max_normalized_roundtrip_error=float(np.abs(loaded[:,1:]-ours).max())))
    jsonl(REPORT/'A1_stageA.jsonl',arows);write_json(REPORT/'acne04_geometry.json',dict(status='PASS',images=geometry,source_annotation_sha256=sha(ROOT/'acne04v2/Acne04-v2_annotations.json'),old_train=816,retained=len(arows),quarantined=816-len(arows),tiny_boxes_dropped=0))
    # B uses exactly the delivered RR crop windows; source pixels read on demand.
    coco=read_json(DATA/'coco/train.json');ims={r['id']:r for r in coco['images']};brows=[];crows=[]
    for r in read_jsonl(DATA/'recall_recovery_v1/manifest.jsonl'):
        im=ims[r['parent_image_id']];r=copy.deepcopy(r);r.pop('file',None);r.update(source=str(DATA/im['file_name']),tile_size=1920 if r['kind']=='tile' else 0);brows.append(r)
        if r['kind']=='full':
            rr=copy.deepcopy(r);rr['annotations']=[dict(a,class_id=0) for a in rr['annotations'] if a['class_id']<5]
            crows.append(rr)
    assert sum(r['kind']=='full' for r in brows)==190 and sum(r['kind']=='tile' for r in brows)==928
    jsonl(REPORT/'stageB.jsonl',brows);jsonl(REPORT/'C0_stageA.jsonl',crows)
    # ACNE04 deterministic QA overlays including densest and smallest boxes.
    qrows=[arows[0],max(arows,key=lambda r:len(r['annotations'])),min(arows,key=lambda r:min((a['tile_box'][2]-a['tile_box'][0]) for a in r['annotations']))]
    canvas=Image.new('RGB',(1200,450),'black')
    for i,r in enumerate(qrows):
        im=Image.open(r['source']).convert('RGB');d=ImageDraw.Draw(im)
        for a in r['annotations']:d.rectangle(a['tile_box'],outline='lime',width=3)
        im.thumbnail((400,420));canvas.paste(im,(i*400,0));ImageDraw.Draw(canvas).text((i*400,425),r['id'],fill='white')
    canvas.save(qa/'acne04_geometry.png')
    # Kaggle image-level CSVs: hash and cross-split audit, never detector supervision.
    kgroups=defaultdict(list)
    for p in kp:kgroups[by_path[str(p.resolve())]['sha256']].append(str(p))
    duplicates=[g for g in kgroups.values() if len(g)>1]
    ka=dict(images=len(kp),csvs=[dict(path=str(p),sha256=sha(p),header=p.read_text().splitlines()[0]) for p in kaggle.rglob('*.csv')],redundant_byte_copies=sum(len(g)-1 for g in duplicates),cross_split_groups=[g for g in duplicates if len({Path(p).parent.name for p in g})>1],role='DEFERRED_CLASSIFIER_ONLY; no lesion boxes; Cyst not mapped to nodule')
    write_json(REPORT/'kaggle_audit.json',ka)
    write_json(REPORT/'detectdataskin_audit.json',dict(images=sum(r['dataset']=='detectdataskin2' for r in old),screened=len(screened['images']),role='DEFERRED: external exploratory source; original ZIP split leakage; no training',ontology='Bekas Jerawat not scar subtype; Cysts not nodule',prior_audit_sha256=sha(ROOT/'reports/detectdataskin2_audit/audit_report.md')))
    write_json(REPORT/'split_lineage.json',dict(at=now(),protected_reference_images=len(refs),lineage_sha256=sha(ROOT/'datasets/selfie_v1/lineage.jsonl'),quarantine_count=len(quarantine),acne04_old_train=816,acne04_retained=len(arows),memi_groups=len(groups),method='Recomputed SHA256, original filename, 64-bit pHash <=4 under all 8 rotations/flips; all prior clinical roles and screened external set protected',limitation='Inferred source groups, not verified people. Full-image pHash cannot guarantee detection of arbitrary crops or same-person different views. Existing lineage groups conservatively protected. No independence claim.',test_labels_used_for_training_or_tuning=False))
    write_json(REPORT/'data_inventory.json',dict(at=now(),acne04_published=len(raw['images']),acne04_prepared=len(phase['images']),acne04_splits=phase['counts'],acne04_v3_train=len(arows),acnedet_train=190,acnedet_rr_tiles=928,memi_pairs=131,kaggle_images=len(kp),old_source_counts=dict(Counter(r['dataset'] for r in old)),fingerprints_sha256=sha(cachepath)))
    sources=[dict(source='ACNE04-v2',images=1204,local_images=1167,role='localization-only old train after quarantine',license='No explicit LICENSE in author repository; research provenance retained; commercial rights unverified',url='https://github.com/AIpourlapeau/acne04v2',sha256=sha(ROOT/'acne04v2/Acne04-v2_annotations.json')),
        dict(source='ACNE-DET',images=276,local_images=275,role='frozen split; source ID40 remains quarantined',license='See frozen V1 source audit; no new rights inferred',url='local author labelme archive',sha256=sha(ROOT/'data_raw/labelme.zip')),
        dict(source='MEMI-DS',images=131,local_images=131,role='prepare paired segmentation masks; conditional warmup',license='Official metadata retrieval pending; no redistribution',url='https://api.figshare.com/v2/articles/29209229',sha256=sha(ROOT/'data_raw/MEMI-DS.zip')),
        dict(source='Kaggle Acne Dataset Image version1',images=len(kp),local_images=len(kp),role='defer classifier; image-level labels only',license='Kaggle page not readable via web tool; local metadata checked separately; unverified',url='https://www.kaggle.com/datasets/tiswan14/acne-dataset-image',sha256=hashlib.sha256(''.join(sorted(kgroups)).encode()).hexdigest()),
        dict(source='DetectDataSkin-2',images=3462,local_images=1275,role='defer; retain exploratory status',license='CC BY4.0 export; underlying per-image rights unverified',url='https://app.roboflow.com/datasets/detectdataskin-2-y4fto/1',sha256=sha(ROOT/'datasets/detectdataskin2_screened/annotations.coco.json'))]
    write_csv(REPORT/'source_register.csv',sources,list(sources[0]))
    task(2,'DONE','source_register.csv; data_inventory.json; fingerprints.json')
    task(3,'DONE','overlap_groups.csv; quarantine.csv; split_lineage.json; conservative screening limitations recorded')
    task(4,'IN_PROGRESS','A1_stageA.jsonl; acne04_geometry.json; qa/acne04_geometry.png','Visual review of conversion')
    task(5,'DONE','C0_stageA.jsonl; stageB.jsonl; only original five acne labels collapsed in A')
    task(6,'IN_PROGRESS','memi_pairs.jsonl; memi_preparation.json; qa/memi_conversion.png','Visual ontology review; no MEMI train yet')
    task(7,'DONE','kaggle_audit.json; detectdataskin_audit.json; both training branches deferred')
    print('PREPARATION COMPLETE',len(arows),'ACNE04 train images',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','audit']);a=p.parse_args()
    preflight() if a.action=='preflight' else audit()
