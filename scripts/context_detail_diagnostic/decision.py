from .common import *
def main():
 assert read_json(RD/'reproduction.json')['status']=='PASS' and read_json(RD/'fusion_checks.json')['status']=='PASS'
 a=read_json(RD/'canvas/A1000_A-only/metrics.json');ab=read_json(RD/'canvas/A1000_AplusB/metrics.json');c=ab['cohorts'];m=ab['points']['0.1'];ref=a['points']['0.1']
 gates=dict(tiny=c['tiny']['TP']>=95,nodule=c['nodule']['TP']==20,atrophic=c['atrophic_scar']['TP']>=150,hypertrophic=c['hypertrophic_scar']['TP']>=28,precision=m['precision']+1e-12>=ref['precision'],FP=m['FP_per_canvas']<=ref['FP_per_canvas']+1e-12)
 skip=all(gates.values());remaining=10800-used('gpu');estimate=read_json(D2U/'A/run_manifest.json')['session_seconds']+900
 decision='SKIP_M_REDUNDANT' if skip else 'RUN_M' if remaining>estimate else 'INCOMPLETE_BUDGET'
 write_json(RD/'pre_M_decision.json',dict(at=now(),decision=decision,checks=gates,reference_A_only=dict(cohorts=a['cohorts'],point=ref),A_same_weights_AplusB=dict(cohorts=c,point=m),estimated_M_seconds=estimate,remaining_GPU_seconds=remaining,before_any_M_update=True,protocol_sha256=sha(CD/'protocol.json')))
 task(5,'DONE','pre_M_decision.json: '+decision)
 if skip:
  task(6,'SKIPPED_WITH_REASON','SKIP_M_REDUNDANT: existing A1000 A+B meets all fixed pre-M gates');task(7,'SKIPPED_WITH_REASON','SKIP_M_REDUNDANT')
 print('PRE-M',decision,gates,flush=True)
if __name__=='__main__':main()
