"""V02 inspect retained trained branches without mutating/exporting v1 weights."""
import copy
import inspect
import torch
import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.loss import E2ELoss
from .common import *


def main():
    torch.set_num_threads(2)
    b=read_json(BUNDLE);ckpt=torch.load(b['weights'],map_location='cpu',weights_only=False)
    model=(ckpt.get('ema') or ckpt['model']).float().eval();head=model.model[-1]
    init=read_json(ROOT/'configs/skin_multicondition_v1/recall_recovery_finetune_v1.json')['weights']
    prev=torch.load(init,map_location='cpu',weights_only=False);old=(prev.get('ema') or prev['model']).model[-1].float()
    branches={}
    for name in ['cv2','cv3','one2one_cv2','one2one_cv3']:
        branch=getattr(head,name,None);prior=getattr(old,name,None)
        if branch is None or prior is None:branches[name]=dict(present=False);continue
        pairs=list(zip(branch.parameters(),prior.parameters()))
        branches[name]=dict(present=True,parameters=sum(p.numel() for p in branch.parameters()),
            changed_tensors=sum(not torch.equal(p,q) for p,q in pairs),total_tensors=len(pairs),
            max_parameter_delta=max(float((p-q).abs().max()) for p,q in pairs),
            batch_counters=[int(v) for k,v in branch.state_dict().items() if k.endswith('num_batches_tracked')])
    valid=all(v.get('present') and v.get('changed_tensors',0)>0 for v in branches.values())
    shapes={};fusion={}
    with torch.no_grad():
        x=torch.zeros(1,3,320,320)
        for mode in [False,True]:
            probe=copy.deepcopy(model);probe.end2end=mode
            output=probe(x);shapes['one2one' if mode else 'one2many']=list(output[0].shape)
            assert torch.isfinite(output[0]).all()
            h=copy.deepcopy(head);h.end2end=mode;h.fuse()
            fusion[str(mode)]={name:getattr(h,name,None) is not None for name in branches}
    sources={name:inspect.getsource(obj) for name,obj in [('criterion',DetectionModel.init_criterion),('loss',E2ELoss),('forward',Detect.forward),('fuse',Detect.fuse),('mode_setter',Detect.end2end.fset)]}
    write_json(REPORT/'head_audit.json',dict(at=now(),status='PASS' if valid else 'SKIPPED_WITH_REASON',one2many_eligible=valid,
        checkpoint_sha256=sha(b['weights']),initial_checkpoint_sha256=sha(init),framework=ultralytics.__version__,
        branches=branches,CPU_smoke_shapes=shapes,fusion_retained_modules=fusion,sources=sources,
        training_evidence='Completed v1 run + changed branch parameters + shared E2ELoss trains both branches regardless of inference end2end flag',
        inference_selection='nms=False chooses one2one; nms=True chooses one2many before backend fusion. Separate model instance per profile.',
        smoke_image='Pending GPU inference smoke under V03; CPU zero-input verifies shape/finite values only'))
    task('V02','IN_PROGRESS' if valid else 'SKIPPED_WITH_REASON','head_audit.json','GPU smoke and actual-image QA in V03' if valid else 'Skip I2/I3; retain other branches')
    print('Both trained heads available:',valid,'CPU output shapes',shapes,flush=True)


if __name__=='__main__':main()
