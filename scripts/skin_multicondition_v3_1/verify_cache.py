"""T05: compare exact cached counts against unchanged reference matching."""
import numpy as np
from .common import *
from .cache import Cache
from scripts.skin_multicondition_v1.recall_recovery import operating,capped
from scripts.skin_multicondition_v1.error_analysis import classify_errors

def verify(coco,records,cache,thresholds,ids=None):
    c,rs=subset(coco,records,cache.ids if ids is None else ids)
    expected=operating(c,rs,thresholds);gt,fp=classify_errors(c,rs,thresholds);actual=cache.metrics(thresholds,ids)
    assert actual['TP']==expected['counts']['TP'] and actual['FP']==expected['counts']['FP']
    for k,name in enumerate(LABELS):
        for field in ['TP','FP','FN','GT']:assert actual['per_class'][k][field]==expected['per_class'][name][field],(name,field)
    for s in SIZES:assert actual['per_size'][s]['TP']==sum(r['kind']=='TP' and r['size']==s for r in gt)
    assert len(fp)==actual['FP']
    return dict(TP=actual['TP'],FP=actual['FP'],TP_small=actual['per_size']['lt8px']['TP'])

def fixtures():
    c=dict(images=[dict(id=1,width=1280,height=1280)],categories=[dict(id=i+1,name=n) for i,n in enumerate(LABELS)],annotations=[dict(id=1,image_id=1,category_id=1,bbox=[0,0,4,4],area=16,iscrowd=0),dict(id=2,image_id=1,category_id=1,bbox=[20,20,10,10],area=100,iscrowd=0)])
    def p(box,score,k=0):return dict(bbox_xyxy=box,detector_score=score,class_id=k,label=LABELS[k])
    records=[dict(image_id=1,image_size=[1280,1280],predictions=[p([0,0,4,4],.5),p([0,0,4,4],.5),p([20,20,30,30],.5),p([80,80,90,90],.001)])]
    cache=Cache(c,records);a=verify(c,records,cache,[.5]*8);b=verify(c,records,cache,[np.nextafter(.5,1)]*8);z=verify(c,records,cache,[.001]*8)
    assert (a['TP'],a['FP'],a['TP_small'])==(2,1,1) and b['TP']==b['FP']==0 and z['FP']==2
    empty=[dict(image_id=1,image_size=[1280,1280],predictions=[])]
    verify(c,empty,Cache(c,empty),[1.]*8)
    c2=dict(c,annotations=[dict(id=3,image_id=1,category_id=2,bbox=[20,20,10,10],area=100,iscrowd=0)])
    raw=[dict(image_id=1,image_size=[1280,1280],predictions=[p([100,100,110,110],.8)]*500+[p([20,20,30,30],.2,1)])]
    view=capped(raw,500);th=[.9,.1]+[1.]*6
    assert Cache(c2,view).metrics(th)['TP']==0
    assert Cache(c2,raw).metrics(th)['TP']==1,'Fixture must detect incorrect filter-before-cap order'
    return dict(equal_score_all_retained=True,one_to_one_duplicate_FP=True,empty_predictions=True,unsupported_GT_is_None=Cache(c,empty).metrics([1.]*8)['per_class'][7]['recall'] is None,cap_before_threshold=True)

def main(deadline):
    task(5,'IN_PROGRESS','20+ vector checks per model, boundary/equality/duplicate/empty/cap fixtures, calibration tables')
    cfg=read_json(CONFIG/'protocol.json');assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['protocol_sha256']
    coco,recs,manifest=load_inputs();grids=read_json(CONFIG/'threshold_grids.json');folds=read_json(REPORT/'fold_manifest.json')['folds'];tests={}
    for name,records in recs.items():
        cache=Cache(coco,records);rng=np.random.default_rng(2026);vectors=[[.001]*8,[1.]*8,[.25]*8,manifest['models'][name]['old_thresholds']]
        for _ in range(20):
            vectors.append([float(rng.choice([p['detector_score'] for r in records for p in r['predictions'] if p['class_id']==k])) for k in range(8)])
        vectors.append([float(np.nextafter(x,1.)) for x in vectors[-1]])
        tests[name]=[]
        for i,th in enumerate(vectors):
            assert time.monotonic()<deadline,'INCOMPLETE_BUDGET'
            tests[name].append(dict(index=i,thresholds=th,**verify(coco,records,cache,th)))
        for f in folds:verify(coco,records,cache,manifest['models'][name]['old_thresholds'],f['fit_ids'])
        for sub,g in grids[name].items():
            table=cache.table(g['grids'],g['fit_ids']);gt,sz=cache.denominators(g['fit_ids']);path=REPORT/'class_curves'/f'{name}_{sub}.json'
            write_json(path,dict(model=name,subset=sub,fit_ids=g['fit_ids'],GT_class=gt.tolist(),GT_size=sz.tolist(),columns=['TP','FP','TP_lt8px','TP_8_16px','TP_16_32px','TP_ge32px'],thresholds=g['grids'],counts=[a.tolist() for a in table],unsupported_classes=g['unsupported_classes']))
        print(now(),'CACHE VERIFIED',name,len(vectors),'vectors and8 calibration subsets',flush=True)
    fx=fixtures();assert all(fx.values())
    write_json(REPORT/'cache_equivalence.json',dict(at=now(),status='PASS',model_checks=tests,fixtures=fx,threshold_vectors_per_model=25,group_separation=all(not set(f['fit_ids'])&set(f['held_ids']) for f in folds),note='Stable greedy same-class matching means adding lower-score proposals never rematches previously processed proposals; equal-score groups included in full. TP-small tied to matched GT ID; no approximate lesion counting.'))
    task(5,'DONE','cache_equivalence.json; class_curves/: exact TP/FP/FN/TP-small;25 vectors/model +8 calibration subsets; edge cases PASS')

if __name__=='__main__':
    with session('verify_cache') as deadline:main(deadline)
