"""Locked comparisons and fixed panels after the single L run; cache-only scoring."""
from collections import Counter
import numpy as np
from .common import *
from .metrics import save_canvas

GROUPS=['tiny','nodule','atrophic_scar','hypertrophic_scar']

def metric_row(name,variant,view,m,canvas):
    point=m['points']['0.1'];cohorts=m['cohorts' if canvas else 'canonical_cohorts']
    return dict(model=name,variant=variant,view=view,**{g+'_TP':cohorts[g]['TP'] for g in GROUPS},
        precision=point['precision'],FP_per_unit=point['FP_per_canvas' if canvas else 'FP_per_crop'],AP50=m['AP50'],AP500=m['AP500'])

def transitions(reference,candidate):
    new={r['annotation_id']:r for r in candidate['targets']}
    return [dict(annotation_id=r['annotation_id'],pair_id=r['pair_id'],parent_id=r['parent_id'],class_id=r['class_id'],tiny_A=r['tiny_A'],reference_TP=r['TP'],new_TP=new[r['annotation_id']]['TP'],reference_score=r['score'],new_score=new[r['annotation_id']]['score']) for r in reference['targets']]

def parent_rows(rows):
    parents=[]
    for pid in sorted({t['parent_id'] for t in rows}):
        for group in GROUPS+['all']:
            rr=[r for r in rows if r['parent_id']==pid and (group=='all' or (r['tiny_A'] if group=='tiny' else r['class_id']==LABELS.index(group)))]
            if rr:parents.append(dict(parent_id=pid,cohort=group,GT=len(rr),reference_TP=sum(r['reference_TP'] for r in rr),candidate_TP=sum(r['new_TP'] for r in rr),gains=sum(not r['reference_TP'] and r['new_TP'] for r in rr),losses=sum(r['reference_TP'] and not r['new_TP'] for r in rr)))
    return parents

def stability(folder,model):
    rows=[]
    for step in range(0,1001,50):
        scores=[read_json(folder/f'step_{step:04}'/a/'live/metrics.json') for a in ['A','B']]
        rows.append(dict(model=model,step=step,A_AP50=scores[0]['AP50'],B_AP50=scores[1]['AP50'],a_t=float(np.mean([m['AP50'] for m in scores])),
            **{f'{a}_{g}_TP':m['canonical_cohorts'][g]['TP'] for a,m in zip(['A','B'],scores) for g in GROUPS}))
    V=float(np.mean([max(0,a['a_t']-b['a_t']) for a,b in zip(rows,rows[1:])]))
    collapse=[r['step'] for r in rows if r['step'] in [50,100,150,200] and r['A_AP50']<.01 and r['B_AP50']<.01]
    return dict(rows=rows,V=V,collapse_steps=collapse,collapse_count=len(collapse),a1000=rows[-1]['a_t'])

def baseline_correction():
    rows=[]
    for name in ['B0','A1000','B1000','M1000']:
        for policy in ['A-only','AplusB']:
            old=read_json(D3R/'canvas'/f'{name}_{policy}/metrics.json');new=read_json(RD/'baseline/canvas'/f'{name}_{policy}/metrics.json')
            for variant,m in [('D3_preserved',old),('precision_v1',new)]:rows.append(metric_row(name,variant,policy,m,True))
            diff=transitions(old,new);write_csv(RD/f'correction_transitions_{name}_{policy}.csv',diff,list(diff[0]))
    write_csv(RD/'baseline_correction.csv',rows,list(rows[0]))
    lines=['# Baseline hiệu chỉnh precision_v1','',
        'Wrapper riêng đã khắc phục cache theo feature dtype/device/shape và layout anchors/strides. Không sửa native decoder hoặc postprocess/evaluator. Inference model/input FP32, feature/decode cache AMP FP16; calibration BN FP32 theo protocol gốc. D4 cũ và mọi D2/D3 artifact giữ nguyên.',
        '', 'Acceptance PASS: M98 tensor, B0 hai view và own-view A/B khớp lịch sử đến sai khác0; roundtrip đủ98 tensor của A/B/M cũng exact; M8 pair thuận/đảo exact. Kiểm tra hỏng cache dtype/device/layout, thay đổi feature batch shape và tái sử dụng cache hợp lệ đều PASS trên model thực. Chỉ runtime cache được thay; learned parameters/BN buffers bất biến.',
        '', 'Hai ô cross-view được tái lập bằng decode FP16 và đối chiếu exact với minimal reproduction độc lập D4. Canvas A/B được chấm lại với precision thống nhất ở cả hai view. M và B0 canvas giữ metrics cũ, counts/matching exact và float≤1e-6. Các artifact baseline đã khóa hash trong `baseline_manifest.json` trước BN/L.',
        '', '| Weights | Precision | Canvas | Tiny | Nodule | Atrophic | Hypertrophic | P | FP/canvas | AP50 | AP500 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['model']} | {r['variant']} | {r['view']} | {r['tiny_TP']} | {r['nodule_TP']} | {r['atrophic_scar_TP']} | {r['hypertrophic_scar_TP']} | {r['precision']:.6f} | {r['FP_per_unit']:.6f} | {r['AP50']:.8f} | {r['AP500']:.8f} |")
    lines+=['','Số trước/sau là ảnh hưởng precision/matching, không phải cải thiện learned weights. Native và cache stress nằm trong `baseline/`; mỗi target chuyển TP có trong `correction_transitions_*.csv`. Không thay số trong D3 hoặc D4 cũ.']
    (RD/'BASELINE_CORRECTION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    assert read_json(RD/'baseline_manifest.json')['status']=='PASS'
    pre=read_json(RD/'pre_L_decision.json');hasL=pre['decision']=='RUN_L'
    if hasL:assert read_json(UD/'L/run_manifest.json')['status']=='COMPLETE'
    task(8,'IN_PROGRESS','Final cache scoring, gates, fixed panels')
    with session('cpu','final_canvas_comparison_trajectory_and_panels'):
        baseline_correction()
        if hasL:
            for step in [0,400,1000]:
                root=RD/'L_canvas'/f'step_{step:04}'
                a,b=[read_jsonl(UD/'L'/f'step_{step:04}'/view/'live/predictions.jsonl') for view in ['A','B']]
                save_canvas('L'+str(step),a,b,root=root)
        rows=[]
        for name in ['A1000','B1000','M1000']:
            for variant in ['original','BN']:
                for arm in ['A','B']:
                    path=RD/'baseline/native'/f'{name}_{arm}' if variant=='original' else RD/'native'/f'{name}_BN_{arm}'
                    rows.append(metric_row(name,variant,'native_'+arm,read_json(path/'metrics.json'),False))
                for policy in ['A-only','AplusB']:
                    path=RD/'baseline/canvas'/f'{name}_{policy}' if variant=='original' else RD/'canvas'/f'{name}_BN_{policy}'
                    rows.append(metric_row(name,variant,'canvas_'+policy,read_json(path/'metrics.json'),True))
        if hasL:
            for arm in ['A','B']:rows.append(metric_row('L1000','original','native_'+arm,read_json(UD/'L/step_1000'/arm/'live/metrics.json'),False))
            for policy in ['A-only','AplusB']:rows.append(metric_row('L1000','original','canvas_'+policy,read_json(RD/'L_canvas/step_1000'/f'L1000_{policy}/metrics.json'),True))
        write_csv(RD/'comparison.csv',rows,list(rows[0]))
        m=read_json(RD/'baseline/canvas/M1000_AplusB/metrics.json');candidate_path=RD/'L_canvas/step_1000/L1000_AplusB' if hasL else RD/'canvas/M1000_BN_AplusB'
        candidate=read_json(candidate_path/'metrics.json');which='L1000' if hasL else 'M1000_BN'
        paired=transitions(m,candidate);write_csv(RD/'paired_transitions.csv',paired,list(paired[0]));parents=parent_rows(paired);write_csv(RD/'parent_distribution.csv',parents,list(parents[0]))
        bn=read_json(RD/'canvas/M1000_BN_AplusB/metrics.json');bt=transitions(m,bn);write_csv(RD/'BN_paired_transitions.csv',bt,list(bt[0]));bp=parent_rows(bt);write_csv(RD/'BN_parent_distribution.csv',bp,list(bp[0]))
        c=candidate['cohorts'];p=candidate['points']['0.1'];ref=m['points']['0.1']
        pilot={g:c[g]['TP']>=minimum for g,minimum in zip(GROUPS,[94,20,150,28])}
        pilot.update(precision=p['precision']>=ref['precision'],FP=p['FP_per_canvas']<=ref['FP_per_canvas'],AP500=candidate['AP500']>=m['AP500'])
        quality=stable=None;ss={}
        if hasL:
            ss={name:stability(folder,name) for name,folder in [('M',D3U/'M'),('L',UD/'L')]}
            a,b=ss['M'],ss['L'];stable=dict(early_collapse_not_increased=b['collapse_count']<=a['collapse_count'],V_ratio=None if a['V']==0 else b['V']<=.75*a['V'],a1000_drop_max02=b['a1000']>=a['a1000']-.02)
            quality={g:c[g]['TP']>=minimum for g,minimum in zip(GROUPS,[87,12,144,26])};quality.update(precision=p['precision']>=ref['precision'],FP=p['FP_per_canvas']<=ref['FP_per_canvas'],AP500=candidate['AP500']>=m['AP500'])
            write_json(RD/'stability.json',dict(at=now(),models=ss,gates=stable,LR_STABILITY_SIGNAL=all(v is True for v in stable.values()) if a['V'] else None,V_zero_control='N/A when control V=0; no artificial epsilon'))
            curve=ss['M']['rows']+ss['L']['rows'];write_csv(RD/'learning_curves.csv',curve,list(curve[0]))
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
            for name in ['M','L']:
                r=ss[name]['rows'];steps=[x['step'] for x in r]
                axs[0].plot(steps,[x['a_t'] for x in r],label=name)
                for arm in ['A','B']:
                    axs[1].plot(steps,[x[arm+'_tiny_TP'] for x in r],label=name+' '+arm)
                    axs[2].plot(steps,[x[arm+'_nodule_TP'] for x in r],label=name+' '+arm)
            for ax,title in zip(axs,['Mean native AP50','Native tiny TP/100','Native nodule TP/20']):ax.set_title(title);ax.set_xlabel('Successful updates');ax.legend();ax.grid(alpha=.2)
            fig.savefig(RD/'learning_curves.png',dpi=160);plt.close(fig)
            # Window diagnostics use exactly the same trace schema as M.
            windows=[];assign=[];score_rows=[]
            for name,folder in [('M',D3U/'M'),('L',UD/'L')]:
                trace=read_jsonl(folder/'loss_trace.jsonl')
                for low,high in [(1,100),(301,500),(901,1000)]:
                    rr=trace[low-1:high];grad=np.array([r['gradient_norm'] for r in rr])
                    windows.append(dict(model=name,window=f'{low}-{high}',mean_loss=float(np.mean([r['loss'] for r in rr])),mean_preclip_gradient=float(grad.mean()),fraction_preclip_gt10=float((grad>10).mean()),AMP_skips=max(r['skips'] for r in rr),**{k:float(np.mean([r['loss_components'][k] for r in rr])) for k in rr[0]['loss_components']}))
                    for head in ['one2many','one2one']:
                        for k,label in enumerate(LABELS):assign.append(dict(model=name,window=f'{low}-{high}',head=head,label=label,positive_assignments=sum(r['assignments'][head]['per_class'][k] for r in rr)))
                for step in [0,400,1000]:
                    for arm in ['A','B']:
                        records=read_jsonl(folder/f'step_{step:04}'/arm/'live/predictions.jsonl')
                        for k,label in enumerate(LABELS):
                            values=np.array([p['detector_score'] for r in records for p in r['predictions'] if p['class_id']==k])
                            score_rows.append(dict(model=name,step=step,view=arm,label=label,count=len(values),q10=float(np.quantile(values,.1)) if len(values) else None,median=float(np.median(values)) if len(values) else None,q90=float(np.quantile(values,.9)) if len(values) else None,above01=int((values>=.1).sum())))
            write_csv(RD/'trajectory_summary.csv',windows,list(windows[0]));write_csv(RD/'assignment_windows.csv',assign,list(assign[0]));write_csv(RD/'score_distributions.csv',score_rows,list(score_rows[0]))
        pilot_pass=all(pilot.values());quality_pass=all(quality.values()) if quality else None
        stability_pass=all(v is True for v in stable.values()) if stable and ss['M']['V'] else None
        outcome='BN_SIGNAL' if not hasL else 'LR_SIGNAL' if quality_pass or stability_pass else 'NO_USEFUL_SIGNAL'
        if pilot_pass:
            next_action='DESIGN_ONE_CONTROLLED_FULL_TRAIN_PILOT_ONLY'
        else:next_action='AUDIT_EXISTING_DATA_LABEL_DISTRIBUTION_NO_MORE_49_PAIR_SEARCH'
        write_json(RD/'decision.json',dict(at=now(),status='PENDING_VISUAL_REVIEW',outcome=outcome,primary_variant=which,BN_SIGNAL_USEFUL=pre['BN_SIGNAL_USEFUL'],LR_STABILITY_SIGNAL=stability_pass,LR_QUALITY_SIGNAL=quality_pass,
            stability_gates=stable,quality_gates=quality,pilot_gates=pilot,gate7_3=pilot_pass,next_action=next_action,
            primary_counts=c,baseline_counts=m['cohorts'],precision=p['precision'],FP_per_canvas=p['FP_per_canvas'],AP500=candidate['AP500'],active_serving_changed=False,V5_started=False))
        # Lock and apply a two-direction panel quota independent of final model quality.
        rule=read_json(CD/'panel_protocol.json');priority=lambda r:(0 if r['tiny_A'] else 1 if r['class_id']==4 else 2 if r['class_id'] in [6,7] else 3,r['annotation_id'])
        changed=sorted([r for r in paired if r['reference_TP']!=r['new_TP']],key=priority)
        gains=[r for r in changed if r['new_TP']];losses=[r for r in changed if not r['new_TP']]
        selected=gains[:6]+losses[:6];selected_ids={r['annotation_id'] for r in selected}
        selected+= [r for r in changed if r['annotation_id'] not in selected_ids][:12-len(selected)];selected.sort(key=priority)
        def variant(name,path):return (name,read_jsonl(path/'predictions.jsonl'),read_json(path/'metrics.json'))
        from scripts.optimization_stability_diagnostic.evidence_cpu import panel
        panel(selected,[variant('M1000 corrected',RD/'baseline/canvas/M1000_AplusB'),variant(which,candidate_path)],RD/'transition_panel')
        a=read_json(RD/'baseline/canvas/A1000_AplusB/metrics.json');mm={t['annotation_id']:t for t in m['targets']}
        lost=[t for t in a['targets'] if t['class_id']==4 and t['TP'] and not mm[t['annotation_id']]['TP']]
        assert len(lost)==8
        panel(lost,[variant('A1000 corrected',RD/'baseline/canvas/A1000_AplusB'),variant('M1000 corrected',RD/'baseline/canvas/M1000_AplusB')],RD/'M_lost_nodule_panel')
        write_json(RD/'panel_manifest.json',dict(at=now(),status='PENDING_DIRECT_REVIEW',rule=rule,rule_sha256=sha(CD/'panel_protocol.json'),primary=which,
            transitions=selected,gains_total=len(gains),losses_total=len(losses),gains_shown=sum(r['new_TP'] for r in selected),losses_shown=sum(not r['new_TP'] for r in selected),M_lost_nodules=lost,
            legend='GT red; same-class predictions green>=0.1 and orange0.001..0.1; all technical matching, no medical relabel'))
    print('COMPARISONS READY',outcome,'pilot',pilot_pass,flush=True)

if __name__=='__main__':main()
