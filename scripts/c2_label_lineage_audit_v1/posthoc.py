"""Step 5 (POST-HOC, not pre-registered): per-image polygon granularity of nodule/hypertrophic, noticed while viewing panels
(very coarse 5-15 vertex polygons in val images 93/94). Descriptive only; never used for a decision rule.
python -m scripts.c2_label_lineage_audit_v1.posthoc   -> posthoc_polygon_granularity.json"""
import pickle
from collections import defaultdict

import numpy as np

from .common import *


def main():
    assert_protocol_locked()
    with cpu_session('posthoc'):
        F = pickle.load(open(RF/'_flags.pkl', 'rb'))
        rows = F['rows']
        out = {}
        for lab in ('nodule', 'hypertrophic_scar'):
            per = defaultdict(list)
            for r in rows:
                if r['source_label'] == lab:
                    per[(r['split'], r['source_id'])].append(r)
            img = []
            for (split, sid), g in per.items():
                v = [r['n_vertices'] for r in g]
                st = [r['C2_2026_TP'] for r in g] if split == 'val' else [r.get('train_TP') for r in g]
                img.append(dict(split=split, image_id=sid, n=len(g), median_vertices=float(np.median(v)), share_le12_vertices=round(np.mean([x <= 12 for x in v]), 3),
                                fit_rate=round(float(np.mean(st)), 3), fit_metric='C2_2026 TP (val)' if split == 'val' else 'B0 train TP'))
            ann = {s: [r for r in rows if r['source_label'] == lab and r['split'] == s] for s in ('train', 'val')}
            coarse = {s: dict(n=len(a), le12=sum(r['n_vertices'] <= 12 for r in a), images_with_le12=len({r['source_id'] for r in a if r['n_vertices'] <= 12}),
                              fit_le12=round(float(np.mean([(r['C2_2026_TP'] if s == 'val' else r.get('train_TP')) for r in a if r['n_vertices'] <= 12])), 3) if any(r['n_vertices'] <= 12 for r in a) else None,
                              fit_gt12=round(float(np.mean([(r['C2_2026_TP'] if s == 'val' else r.get('train_TP')) for r in a if r['n_vertices'] > 12])), 3))
                      for s, a in ann.items()}
            out[lab] = dict(coarse_polygons_le12_vertices=coarse, images=sorted(img, key=lambda d: (d['split'], -d['n'])))
        write_json(RF/'posthoc_polygon_granularity.json', dict(at=now(), status='POST_HOC_DESCRIPTIVE_NOT_PREREGISTERED',
                                                              note='Vertex count reflects drawing granularity (tool/annotator/round), not lesion type or label correctness. Not used in any decision rule.', **out))
        for lab in out:
            print(lab, out[lab]['coarse_polygons_le12_vertices'])
            print([ (d['split'], d['image_id'], d['n'], d['median_vertices'], d['fit_rate']) for d in out[lab]['images'] if d['n'] >= 5])


if __name__ == '__main__':
    main()
