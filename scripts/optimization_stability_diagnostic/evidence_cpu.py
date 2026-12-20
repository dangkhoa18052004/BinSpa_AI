"""Cache-only evidence, trajectory details and fixed technical-review panels."""
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from .common import *
from scripts.context_detail_diagnostic.scoring import canvas_coco
from scripts.small_lesion_scale_diagnostic_shifted.evaluation import make_coco
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions


def panel(cases, variants, folder):
    from scripts.skin_multicondition_v1.recall_recovery import read_bgr
    pairs=read_json(D2R/'paired_manifest.json')['pairs']
    folder.mkdir(parents=True,exist_ok=True)
    for j,t in enumerate(cases):
        pair=pairs[t['pair_id']]
        assert sha(pair['A']['source'])==pair['A']['source_sha256']
        original=Image.fromarray(read_bgr(pair['A']['source'])[:,:,::-1].copy()).crop(tuple(pair['A']['window']))
        target=next(a for a in pair['A']['annotations'] if a['annotation_id']==t['annotation_id'])['tile_box']
        # Fixed local view around GT for readable boxes; same crop in both columns.
        x,y,xx,yy=target;side=max(100.,2.5*max(xx-x,yy-y));cx=(x+xx)/2;cy=(y+yy)/2
        side=min(side,min(original.size));left=max(0,min(original.width-side,cx-side/2));top=max(0,min(original.height-side,cy-side/2));crop=(int(left),int(top),int(left+side),int(top+side))
        sheet=Image.new('RGB',(1000,550),'#222222');d=ImageDraw.Draw(sheet)
        for col,(name,records,metrics) in enumerate(variants):
            pic=original.copy();pdraw=ImageDraw.Draw(pic)
            pdraw.rectangle(target,outline='red',width=max(2,int(side/100)))
            for p in records[t['pair_id']]['predictions']:
                if p['class_id']==t['class_id'] and p['detector_score']>=.001:
                    pdraw.rectangle(p['bbox_xyxy'],outline='lime' if p['detector_score']>=.1 else 'orange',width=max(1,int(side/180)))
            pic=pic.crop(crop).resize((500,500));sheet.paste(pic,(col*500,0))
            mt=next(a for a in metrics['targets'] if a['annotation_id']==t['annotation_id'])
            d.text((col*500+5,505),f"{name}  ID {t['annotation_id']}  TP {mt['TP']}",fill='white')
            score=mt.get('score');d.text((col*500+5,525),f"matched score {score}",fill='white')
        sheet.save(folder/f'{j:02}.jpg')
    for start in range(0,len(cases),4):
        sheet=Image.new('RGB',(1000,1100),'#222222')
        for n in range(min(4,len(cases)-start)):
            im=Image.open(folder/f'{start+n:02}.jpg').resize((500,275));sheet.paste(im,((n%2)*500,(n//2)*550))
        sheet.save(folder/f'contact_{start//4}.jpg')


def main():
    import torch
    torch.set_num_threads(4)
    with session('cpu','AP50_supplement_trajectory_scores_and_panels'):
        checked=[];cached=torch.load(D2U/'paired_tensors_uint8.pt',weights_only=False)
        canvas=canvas_coco(read_json(D2R/'paired_manifest.json')['pairs'])
        native={a:make_coco(cached[k::2]) for k,a in enumerate(['A','B'])}
        for record in read_json(RD/'reproduction.json')['results']:
            path=Path(record['path']);old=read_json(path)
            arm=old.get('native_view') or (path.parent.name[-1] if path.parent.name[-1] in ['A','B'] else path.parent.parent.name)
            coco=canvas if record['kind']=='canvas' else native[arm]
            records=read_jsonl(path.parent/'predictions.jsonl')
            ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
            delta=abs(ap['AP50']-old['AP50']);assert delta<=1e-6
            checked.append(dict(path=str(path),AP50=ap['AP50'],max_abs=delta))
        write_json(RD/'reproduction_AP50_supplement.json',dict(at=now(),status='PASS',checked=checked))
        rows=[];assign=[]
        for model,folder in [('A',D2U/'A'),('B',D2U/'B'),('M',D3U/'M')]:
            trace=read_jsonl(folder/'loss_trace.jsonl')
            for low,high in [(1,100),(301,500),(901,1000)]:
                rr=trace[low-1:high]
                components=rr[0].get('loss_components',{})
                rows.append(dict(model=model,window=f'{low}-{high}',components={k:float(np.mean([r['loss_components'][k] for r in rr])) for k in components} if components else 'MISSING'))
                for head in ['one2many','one2one']:
                    for k,label in enumerate(LABELS):
                        assign.append(dict(model=model,window=f'{low}-{high}',head=head,label=label,total_positive_assignments=sum(r['assignments'][head]['per_class'][k] for r in rr)))
        write_json(RD/'loss_components_summary.json',rows);write_csv(RD/'assignment_windows.csv',assign,list(assign[0]))
        scores=[];curve=[]
        for step in range(0,1001,50):
            ap=[]
            for arm in ['A','B']:
                folder=D3U/'M'/f'step_{step:04}'/arm/'live';m=read_json(folder/'metrics.json');ap.append(m['AP50'])
                if step in [0,400,1000]:
                    for k,label in enumerate(LABELS):
                        vals=np.array([p['detector_score'] for r in read_jsonl(folder/'predictions.jsonl') for p in r['predictions'] if p['class_id']==k])
                        scores.append(dict(step=step,view=arm,label=label,count=len(vals),q10=float(np.quantile(vals,.1)) if len(vals) else None,median=float(np.median(vals)) if len(vals) else None,q90=float(np.quantile(vals,.9)) if len(vals) else None,above01=int((vals>=.1).sum())))
            curve.append(dict(step=step,A_AP50=ap[0],B_AP50=ap[1],a_t=float(np.mean(ap))))
        V=float(np.maximum(0,np.diff([-r['a_t'] for r in curve])).mean())
        collapse=[r['step'] for r in curve if r['step'] in [50,100,150,200] and r['A_AP50']<.01 and r['B_AP50']<.01]
        write_json(RD/'M_stability.json',dict(source='historical cached predictions; no L comparator after technical stop',curve=curve,V=V,early_collapse_steps=collapse,a1000=curve[-1]['a_t'],L='NOT_RUN_STOP_TECHNICAL'))
        write_csv(RD/'score_distributions.csv',scores,list(scores[0]))
        def variant(name,folder):return (name,read_jsonl(folder/'predictions.jsonl'),read_json(folder/'metrics.json'))
        ref=variant('A1000 historical',D3R/'canvas/A1000_AplusB');old=variant('M1000 historical',D3R/'canvas/M1000_AplusB')
        lost=read_json(D3R/'M_nodule_score_evidence.json')['lost'];assert len(lost)==8
        panel(lost,[ref,old],RD/'panel_M_lost_nodules')
        variants=[variant(mode,RD/'runtime_cache_reproduction/canvas'/f'M1000_{mode}_AplusB') for mode in ['rebuild_cache','loaded_cache']]
        a={t['annotation_id']:t for t in variants[0][2]['targets']};b={t['annotation_id']:t for t in variants[1][2]['targets']}
        transitions=[dict(annotation_id=k,pair_id=t['pair_id'],parent_id=t['parent_id'],class_id=t['class_id'],tiny_A=t['tiny_A'],reference_TP=t['TP'],new_TP=b[k]['TP'],reference_score=t['score'],new_score=b[k]['score']) for k,t in a.items()]
        write_csv(RD/'paired_transitions.csv',transitions,list(transitions[0]))
        changed=[a[r['annotation_id']] for r in transitions if r['reference_TP']!=r['new_TP']]
        selected=sorted(changed,key=lambda r:(0 if r['tiny_A'] else 1 if r['class_id']==4 else 2 if r['class_id'] in [6,7] else 3,r['annotation_id']))[:12]
        panel(selected,variants,RD/'panel_runtime_issue')
        parents=[]
        for pid in sorted({t['parent_id'] for t in transitions}):
            for group in ['tiny','nodule','atrophic_scar','hypertrophic_scar','all']:
                rr=[r for r in transitions if r['parent_id']==pid and (group=='all' or (r['tiny_A'] if group=='tiny' else r['class_id']==LABELS.index(group)))]
                if rr:parents.append(dict(parent_id=pid,group=group,GT=len(rr),gains=sum(not r['reference_TP'] and r['new_TP'] for r in rr),losses=sum(r['reference_TP'] and not r['new_TP'] for r in rr)))
        write_csv(RD/'parent_distribution.csv',parents,list(parents[0]))
        write_json(RD/'panel_manifest.json',dict(at=now(),status='PENDING_DIRECT_REVIEW',nodule_cases=lost,runtime_cases=selected,runtime_total_changed=len(changed),primary_BN_L_variant='NONE_STOP_TECHNICAL',runtime_comparison='diagnostic coordinate precision only, not BN or quality candidate',legend='GT red; same-class predictions green score>=0.1, orange 0.001<=score<0.1',source_images_unchanged=True))
    print('CPU EVIDENCE AND PANELS SAVED',flush=True)


if __name__=='__main__':main()
