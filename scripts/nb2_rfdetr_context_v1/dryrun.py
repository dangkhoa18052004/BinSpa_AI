"""Technical/resource run only. Never evaluates validation quality."""
import traceback
import torch
import numpy as np
from .common import *
from .engine import Engine

def main():
    assert not (RF/'dryrun.json').exists(), 'dry-run already exists; do not append a second technical run'
    protected_check();t=time.perf_counter();rows=[]
    report=dict(at=now(),main_started=False,status='RUNNING',updates_requested=50,quality_metrics_used=False)
    write_json(RF/'dryrun.json',report)
    try:
        e=Engine()
        write_json(RF/'initialization_report.json',dict(at=now(),init_sha256=sha(INIT),provenance=e.adapter.provenance(),
            model_config=e.adapter.mc.model_dump(mode='json'),train_config=e.adapter.tc.model_dump(mode='json'),
            head_shape=list(e.model.class_embed.weight.shape),criterion_classes=e.adapter.criterion.num_classes,
            postprocess_topk=e.adapter.postprocess.num_select,model_queries=e.model.num_queries,
            fresh_optimizer=len(e.optimizer.state)==0,fresh_EMA=e.ema.updates==0))
        for i in range(50):
            r=e.window();rows.append(r)
            with (UF/'dryrun_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
            print('DRY',i+1,'sec',round(r['seconds'],3),'loss',round(r['loss'],3),'skip',r['skipped'],flush=True)
            storage()
            if i>=11:
                med=float(np.median([r['seconds'] for r in rows[5:]]))
                # Conservative measured train projection +15% and 30min inference/latency/reload reserve.
                estimate=med*5700*1.15+1800+(time.perf_counter()-t)
                report.update(median_window_seconds=med,projected_total_gpu_seconds=estimate,method='median windows after5 *5700 *1.15 +1800 evaluation/reload reserve +dryrun elapsed')
                if estimate>LIMITS['gpu_seconds']:
                    report.update(status='RESOURCE_NOT_READY',reason='measured projection exceeds6h whole-round GPU budget')
                    break
        if report['status']=='RUNNING': report['status']='RESOURCE_MEASUREMENT_PASS'
        report.update(completed_windows=len(rows),successful_updates=e.successful,AMP_skips=e.skips,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_seconds=time.perf_counter()-t,disk=storage())
        write_json(RF/'dryrun.json',report)
        # Keep dry-run snapshot only for QA/reload; never a main initialization.
        if report['status']=='RESOURCE_MEASUREMENT_PASS':e.save(UF/'qa/dry_state.pt')
    except BaseException as ex:
        report.update(status='TECHNICAL_NOT_READY',error=repr(ex),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-t,completed_windows=len(rows))
        write_json(RF/'dryrun.json',report)
        raise
    finally:
        write_json(RF/'gpu_sessions.json',[dict(name='dryrun',seconds=time.perf_counter()-t,status=report['status'])])
        write_json(RF/'training_checks.json',dict(at=now(),status=report['status'],dryrun=report,
            main_started=False,pending=['target/geometry parity','gradient accumulation','EMA reload','full resume equivalence'] if report['status']!='TECHNICAL_NOT_READY' else ['repair technical error']))
    print(report,flush=True)

if __name__=='__main__':main()
