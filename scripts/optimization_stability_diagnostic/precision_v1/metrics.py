from .common import *
from scripts.context_detail_diagnostic.scoring import fuse,canvas_coco,score
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import make_coco,evaluate

def native(items,records,trace,targets,name,view,step=1000):
    return evaluate(make_coco(items),records,trace,targets,name,step)

def save_canvas(name,a,b,root=None):
    manifest=read_json(D2R/'paired_manifest.json');geometry=read_jsonl(D2R/'actual_tensor_geometry.jsonl');coco=canvas_coco(manifest['pairs']);results={}
    for policy in ['A-only','A+B']:
        records,trace=fuse(a,b,manifest['pairs'],geometry,policy)
        out=(Path(root) if root else RD/'canvas')/f"{name}_{policy.replace('+','plus')}"
        jsonl(out/'predictions.jsonl',records);write_json(out/'merge_trace.json',trace)
        m=score(coco,records,manifest['canonical_targets'],name,policy)
        m.update(predictions_sha256=sha(out/'predictions.jsonl'),source_prediction_hashes=dict(A=__import__('hashlib').sha256(__import__('json').dumps(a,sort_keys=True).encode()).hexdigest(),B=__import__('hashlib').sha256(__import__('json').dumps(b,sort_keys=True).encode()).hexdigest()),NMS_suppressed=sum(t['NMS_suppressed'] for t in trace),cap_dropped=sum(t['cap_dropped'] for t in trace))
        write_json(out/'metrics.json',m);results[policy]=m
    return results
