"""Additional crop/lineage screen before protocol lock; never changes old splits."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageOps
from .common import *

def crop_hashes(path):
    with Image.open(path) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('L').resize((128,128)))
    out=[]
    # Predeclared center90/80 and four corner75 percent crops; D4 variants.
    for x,y,size in [(6,6,116),(13,13,102),(0,0,96),(32,0,96),(0,32,96),(32,32,96)]:
        small=cv2.resize(a[y:y+size,x:x+size],(32,32)).astype('float32')
        for flip in [False,True]:
            for k in range(4):
                d=cv2.dct(np.ascontiguousarray(np.rot90(np.fliplr(small) if flip else small,k)))[:8,:8].flatten();bits=d>np.median(d[1:]);v=0
                for b in bits:v=(v<<1)|int(b)
                out.append(v)
    return out

def main():
    assert not (CONFIG/'protocol.json').exists()
    fps=read_json(REPORT/'fingerprints.json');by_path={f['path']:f for f in fps}
    lin=read_jsonl(ROOT/'datasets/selfie_v1/lineage.jsonl')
    bad_groups={r['lineage_group_id'] for r in lin if r['role']!='train' or r.get('quarantined')}
    refs={str((ROOT/r['path']).resolve()) for r in lin if r['lineage_group_id'] in bad_groups}
    refs.update(str((ROOT/'data_raw/detectdataskin2'/r['file_name']).resolve()) for r in read_json(ROOT/'datasets/detectdataskin2_screened/annotations.coco.json')['images'])
    # Canonical split may differ from historical mirror roles: protect all canonical val/test.
    refs.update(str(Path(r['source_path']).resolve()) for r in read_jsonl(DATA/'manifest.jsonl') if r['split']!='train')
    refs=sorted(p for p in refs if p in by_path)
    rows=read_jsonl(REPORT/'A1_stageA.jsonl');memi=read_jsonl(REPORT/'memi_pairs.jsonl')
    candidates=[r['source'] for r in rows]+[r['source'] for r in memi if r['split']!='quarantine']
    paths=sorted(set(refs)|set(candidates));cache=REPORT/'crop_hashes.json'
    if cache.exists():crop=read_json(cache)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:crop=dict(zip(paths,pool.map(crop_hashes,paths)))
        write_json(cache,crop)
    ref_full=np.array([by_path[p]['phash_variants'] for p in refs],dtype=np.uint64)
    ref_crops=np.array([crop[p] for p in refs],dtype=np.uint64)
    overlaps=list(csv.DictReader((REPORT/'overlap_groups.csv').open(encoding='utf8')))
    q=list(csv.DictReader((REPORT/'quarantine.csv').open(encoding='utf8')));blocked=set()
    for p in candidates:
        f=by_path[p]
        a=np.array(crop[p],dtype=np.uint64)
        # Use NumPy bit counts to compare crops in both directions, all rotations/flips.
        d1=np.bitwise_count(ref_crops ^ np.uint64(f['phash_variants'][0])).min(axis=1)
        d2=np.full(len(refs),64,dtype=np.uint8)
        for h in a:d2=np.minimum(d2,np.bitwise_count(ref_full ^ h).min(axis=1))
        ids=np.where(np.minimum(d1,d2)<=4)[0].tolist()
        if p in refs and not ids:ids=[refs.index(p)]
        if ids:
            blocked.add(p);q.append(dict(path=p,source='MEMI' if 'memi_source' in p else 'ACNE04',reason='crop_or_inherited_lineage_overlap',matches=len(ids)))
            for j in ids:overlaps.append(dict(candidate=p,source='supplemental_crop_screen',reference=refs[j],reason='predeclared_crop_pHash_or_protected_lineage',distance=int(min(d1[j],d2[j])),protected=True))
    filtered=[r for r in rows if r['source'] not in blocked]
    # Uniform source-group sampling: merge near-identical retained training images conservatively.
    groups={r['source']:r['source'] for r in filtered}
    def root(p):
        while groups[p]!=p:p=groups[p]
        return p
    for i,a in enumerate(filtered):
        for b in filtered[:i]:
            if min((by_path[a['source']]['phash_variants'][0]^v).bit_count() for v in by_path[b['source']]['phash_variants'])<=4:groups[root(a['source'])]=root(b['source'])
    for r in filtered:r['source_group']=Path(root(r['source'])).stem
    jsonl(REPORT/'A1_stageA.jsonl',filtered)
    mg={r['group_id'] for r in memi if r['source'] in blocked}
    for r in memi:
        if r['group_id'] in mg:r['split']='quarantine'
    jsonl(REPORT/'memi_pairs.jsonl',memi)
    write_csv(REPORT/'quarantine.csv',q,['path','source','reason','matches']);write_csv(REPORT/'overlap_groups.csv',overlaps,['candidate','source','reference','reason','distance','protected'])
    s=read_json(REPORT/'split_lineage.json');s.update(acne04_retained=len(filtered),acne04_training_source_groups=len(set(r['source_group'] for r in filtered)),quarantine_count=len(q),supplemental_crop_screen=dict(protected_images=len(refs),candidate_images=len(candidates),new_blocked=len(blocked),rule='center90/80 + fourcorner75percent crops; allD4; pHash<=4; inherited full lineage groups protected',limitation='Heuristic screening; arbitrary crops and same-person different views can remain undetected'))
    write_json(REPORT/'split_lineage.json',s)
    inv=read_json(REPORT/'data_inventory.json');inv['acne04_v3_train']=len(filtered);write_json(REPORT/'data_inventory.json',inv)
    geo=read_json(REPORT/'acne04_geometry.json');geo.update(retained=len(filtered),quarantined=816-len(filtered),additional_exclusions='overlap_crops.py');write_json(REPORT/'acne04_geometry.json',geo)
    from collections import Counter
    mm=read_json(REPORT/'memi_preparation.json');mm['splits']=dict(Counter(r['split'] for r in memi));write_json(REPORT/'memi_preparation.json',mm)
    write_json(REPORT/'crop_overlap_summary.json',dict(status='PASS',retained=len(filtered),additional_quarantined=len(rows)-len(filtered),memi_quarantined_groups=len(mg),source_groups=inv.get('acne04_training_source_groups',s['acne04_training_source_groups'])))
    print('ADDITIONAL CROP/LINEAGE SCREEN',len(rows),'->',len(filtered),flush=True)

if __name__=='__main__':main()
