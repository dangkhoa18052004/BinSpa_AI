"""Image-level near-duplicate audit for the deferred Kaggle source."""
import numpy as np
from collections import Counter
from .common import *

def main():
    rows=[f for f in read_json(REPORT/'fingerprints.json') if 'AcneDataset' in f['path']]
    refs=np.array([r['phash_variants'] for r in rows],dtype=np.uint64);hits=[]
    for i,r in enumerate(rows):
        distances=np.bitwise_count(refs[:i]^np.uint64(r['phash_variants'][0])).min(axis=1) if i else []
        for j in np.where(np.asarray(distances)<=4)[0]:
            if Path(r['path']).parent.name!=Path(rows[j]['path']).parent.name:
                hits.append(dict(left=r['path'],right=rows[j]['path'],distance=int(distances[j]),reason='pHash<=4 across split, allrotations/flips; suspected related source'))
    a=read_json(REPORT/'kaggle_audit.json');a.update(cross_split_near_duplicate_pairs=len(hits),cross_split_near_duplicate_examples=hits[:30],interpretation='Exact bytes, source-name stems and perceptual hashes are reported separately; heuristic near matches do not establish patient identities. Classifier training deferred.')
    write_json(REPORT/'kaggle_audit.json',a);write_csv(REPORT/'kaggle_cross_split_near_duplicates.csv',hits,['left','right','distance','reason'])
    print('Kaggle near cross-split pairs',len(hits),flush=True)

if __name__=='__main__':main()
