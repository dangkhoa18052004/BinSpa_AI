from collections import Counter,defaultdict
import copy
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.error_analysis import gt_by_image

def detail(row,gts):
    ax,ay,axx,ayy=row['window'];W=axx-ax;H=ayy-ay;assert min(W,H)>=768
    boxes=np.array([g['box'] for g in gts]);areas=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]);candidates=set()
    centers=[((ax+axx)/2,(ay+ayy)/2)]+[((b[0]+b[2])/2,(b[1]+b[3])/2) for b in boxes if ax<=(b[0]+b[2])/2<=axx and ay<=(b[1]+b[3])/2<=ayy]
    for cx,cy in centers:
        for dx in [-256,0,256]:
            for dy in [-256,0,256]:candidates.add((max(ax,min(int(round(cx-384))+dx,axx-768)),max(ay,min(int(round(cy-384))+dy,ayy-768))))
    candidates.update([(ax,ay),(axx-768,ay),(ax,ayy-768),(axx-768,ayy-768)])
    for x,y in sorted(candidates,key=lambda p:((p[0]+384-(ax+axx)/2)**2+(p[1]+384-(ay+ayy)/2)**2,p)):
        width=np.maximum(0,np.minimum(boxes[:,2],x+768)-np.maximum(boxes[:,0],x));height=np.maximum(0,np.minimum(boxes[:,3],y+768)-np.maximum(boxes[:,1],y));fraction=width*height/areas;hit=(width>0)&(height>0)
        if not hit.any() or np.any(hit&(fraction<.5)) or not np.any(fraction>=1-1e-8):continue
        win=[x,y,x+768,y+768];anns,bad=clipped_targets(gts,win);assert not bad
        b=copy.deepcopy(row);b.update(id='detail_'+row['id'],kind='tile',tile_size=768,window=win,annotations=anns);return b
    return None

def main():
    for p in [RD,CD,UD]:p.mkdir(parents=True,exist_ok=True)
    assert not (CD/'manifest.json').exists()
    with session('cpu','full_train_manifest_and_exposures'):
        protected=read_json(ROOT/'reports/optimization_stability_diagnostic/precision_v1/protected_files.json')['hashes']
        for base in ['reports','configs','runs','scripts']:
            for version in ['optimization_stability_diagnostic','context_detail_diagnostic','small_lesion_scale_diagnostic','small_lesion_scale_diagnostic_shifted']:
                root=ROOT/base/version
                for p in root.rglob('*'):
                    if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.tmp':protected[str(p)]=sha(p)
        write_json(RD/'protected_files.json',dict(at=now(),hashes=protected))
        train=read_json(DATA/'coco/train.json');val=read_json(DATA/'coco/val.json');assert len(train['images'])==190 and len(val['images'])==40
        ids={i['id'] for i in train['images']};assert not ids&{i['id'] for i in val['images']}
        source=read_jsonl(ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl');source.sort(key=lambda r:(r['parent_image_id'],0 if r['kind']=='full' else 1,r['id']))
        gts=gt_by_image(train);pairs=[];excluded=[];views=[];index={}
        for row in source:
            b=detail(row,gts[row['parent_image_id']])
            if b is None:
                excluded.append(dict(id=row['id'],parent_id=row['parent_image_id'],kind=row['kind'],reason='No nonempty safe768 detail crop in locked deterministic candidate set'))
                assert row['kind']!='full',f"TECHNICAL_FAILURE: full parent has no eligible detail {row['parent_image_id']}"
                continue
            ix=[]
            for r in [row,b]:
                assert r['split']=='train' and r['parent_image_id'] in ids and all(a['retained_fraction']>=.5 for a in r['annotations'])
                key=(r['parent_image_id'],*r['window'])
                if key not in index:index[key]=len(views);views.append(r)
                ix.append(index[key])
            pairs.append(dict(pair_id=len(pairs),parent_id=row['parent_image_id'],A=ix[0],B=ix[1]))
        assert {p['parent_id'] for p in pairs}==ids
        assert sum(views[p['A']]['kind']=='full' for p in pairs)==190
        union={a['annotation_id'] for p in pairs for a in views[p['A']]['annotations']};assert union=={a['id'] for a in train['annotations']}
        n=len(pairs);rng=np.random.default_rng(2026);schedule=[]
        for epoch in range(1,21):
            aa=rng.permutation(n);bb=rng.permutation(n)
            for pos,(a,b) in enumerate(zip(aa,bb)):
                vi=[pairs[int(a)]['A'],pairs[int(b)]['B']];vv=['A','B']
                if pos%2:vi.reverse();vv.reverse()
                schedule.append(dict(step=len(schedule)+1,epoch=epoch,position=pos,indices=vi,views=vv))
        assert len(schedule)==20*n
        jsonl(CD/'order.jsonl',schedule);write_json(CD/'manifest.json',dict(at=now(),views=views,pairs=pairs,excluded_context_tiles=excluded,all_train_images=190,annotations=len(train['annotations']),all_GT_covered_in_A=True,epochs=20,updates_per_epoch=n,updates_per_branch=20*n,inputs_per_branch=40*n,ratio='one A and one B in every update',unique_views=len(views)))
        per=[];ann_exposure=Counter();parent_exposure=Counter()
        for arm in ['A','B']:
            occurrences=Counter();parents=defaultdict(set);unique=defaultdict(set)
            for p in pairs:
                parent_exposure[(arm,p['parent_id'])]+=20
                for a in views[p[arm]]['annotations']:
                    k=a['class_id'];occurrences[k]+=20;parents[k].add(p['parent_id']);unique[k].add(a['annotation_id']);ann_exposure[(arm,a['annotation_id'])]+=20
            for k,label in enumerate(LABELS):per.append(dict(view=arm,label=label,source_GT=sum(a['category_id']==k+1 for a in train['annotations']),unique_GT_covered=len(unique[k]),parents=len(parents[k]),GT_exposures_20epochs=occurrences[k]))
        write_csv(RD/'class_exposure.csv',per,list(per[0]));jsonl(RD/'annotation_exposure.jsonl',[dict(view=k[0],annotation_id=k[1],exposures=v) for k,v in sorted(ann_exposure.items())]);jsonl(RD/'parent_exposure.jsonl',[dict(view=k[0],parent_id=k[1],inputs=v) for k,v in sorted(parent_exposure.items())])
        for path,h in {r['source']:r['source_sha256'] for r in views}.items():assert sha(path)==h
        write_json(RD/'manifest_lock.json',dict(at=now(),manifest_sha256=sha(CD/'manifest.json'),order_sha256=sha(CD/'order.jsonl'),train_sha256=sha(DATA/'coco/train.json'),val_sha256=sha(DATA/'coco/val.json'),B0_sha256=sha(B0),selection_before_model_inference=True,detail_rule='GT centers/A-center shifted[-256,0,256]^2 +corners; closest to A-center; require nonempty and one intact GT and no retained fraction<0.5; no model scores',annotation_coverage_A=len(union)))
        write_json(RD/'preflight.json',dict(at=now(),GPU=command(['nvidia-smi']),storage=storage(),budget_ceiling=LIMITS,paid_services=False))
        task(0,'DONE','Prior D4 report/design read; local preflight and prior artifact hashes')
        task(1,'DONE',f'All190 train and20814 GT covered;{n} pairs/epoch;{20*n} updates and{40*n} inputs/branch')
        print('MANIFEST',n,'pairs',len(views),'unique views',len(excluded),'excluded optional context tiles','cache_GiB',len(views)*3*1280**2/2**30,flush=True)

if __name__=='__main__':main()
