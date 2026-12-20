"""Paired one-class warmup / eight-class finetune with semantic backbone transfer."""
import argparse
import copy
import gc
import hashlib
import random
import traceback
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.head import Detect
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.data.augment import RandomPerspective
from .common import *
from scripts.skin_multicondition_v2.virtual_data import VirtualDataset
from scripts.skin_multicondition_v2.inference import Predictor
from scripts.skin_multicondition_v1.adapters.yolo import CommonTrainer
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions

def tensor_hash(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def semantic_transfer(source,target):
    """Copy backbone+neck by graph module identity; exclude the entire Detect head."""
    src=source.state_dict();dst=target.state_dict();copied=[];skipped=[]
    assert len(source.model)==len(target.model)
    heads=[i for i,m in enumerate(target.model) if isinstance(m,Detect)]
    assert heads==[len(target.model)-1] and isinstance(source.model[-1],Detect)
    for i,(sm,tm) in enumerate(zip(source.model,target.model)):
        assert type(sm)==type(tm) and sm.f==tm.f, f'Architecture semantic mismatch at module {i}'
    for name,value in dst.items():
        module=int(name.split('.')[1]);row=dict(name=name,module=module,module_type=type(target.model[module]).__name__,shape=list(value.shape),elements=value.numel())
        if module in heads:
            skipped.append(dict(row,reason='Entire Detect module: regression, classification, one2many and one2one heads retained from target',retained_sha256=tensor_hash(value)))
        else:
            assert name in src and src[name].shape==value.shape
            dst[name]=src[name].detach().clone();copied.append(dict(row,source_sha256=tensor_hash(src[name])))
    target.load_state_dict(dst,strict=True)
    for r in copied:assert tensor_hash(target.state_dict()[r['name']])==r['source_sha256']
    for r in skipped:assert tensor_hash(target.state_dict()[r['name']])==r['retained_sha256']
    return dict(policy='graph module identity + tensor name; never Detect head, including box regression',copied=copied,skipped=skipped,copied_elements=sum(r['elements'] for r in copied),retained_elements=sum(r['elements'] for r in skipped))

def initialize(stage,seed,previous,out):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    b0=YOLO(str(WEIGHTS)).model.float()
    if stage=='A':
        target=DetectionModel(copy.deepcopy(b0.yaml),nc=1,verbose=False);target.names={0:'acne_untyped'}
        audit=semantic_transfer(b0,target);audit['head_origin']='new random one-class Detect; deterministic paired seed'
    else:
        assert previous is not None
        last=YOLO(str(previous)).model.float();assert last.model[-1].nc==1
        target=copy.deepcopy(b0);audit=semantic_transfer(last,target);audit.update(head_origin='complete original B0 eight-class Detect restored',stageA_checkpoint=str(previous),stageA_checkpoint_sha256=sha(previous),stageA_weight_view='EMA of last completed A epoch, loaded by YOLO')
        assert list(target.names.values())==LABELS
    target.set_head_attr(max_det=2000)
    torch.save(dict(model=target.cpu(),ema=None,train_args={},epoch=-1,version=__import__('ultralytics').__version__),out)
    audit.update(at=now(),stage=stage,seed=seed,initial_path=str(out),initial_sha256=sha(out),baseline_sha256=sha(WEIGHTS))
    write_json(out.parent/'transfer_audit.json',audit)

def keep_visible_small_boxes(box1,box2,wh_thr=2,ar_thr=100,area_thr=.1,eps=1e-16):
    # Preserve visible subpixel labels; retain geometric clipping/area validity checks.
    return RandomPerspective.box_candidates(box1,box2,wh_thr=0,ar_thr=ar_thr,area_thr=area_thr,eps=eps)

class Dataset(VirtualDataset):
    def get_img_files(self,img_path):return [str(REPORT/'virtual_names'/f"{r['id']}.jpg") for r in self.rows]
    def build_transforms(self,hyp=None):
        transforms=super().build_transforms(hyp)
        def visit(transform):
            if isinstance(transform,RandomPerspective):transform.box_candidates=keep_visible_small_boxes
            for child in getattr(transform,'transforms',[]):visit(child)
        visit(transforms)
        return transforms

class Sampler(torch.utils.data.Sampler):
    def __init__(self,rows,generator,stage):
        self.rows=rows;self.generator=generator;self.stage=stage
        self.full=[i for i,r in enumerate(rows) if r['kind']=='full'];self.pools={}
        for i,r in enumerate(rows):
            if stage=='A' or r['kind']=='tile':self.pools.setdefault(r.get('source_group',r['parent_image_id']),[]).append(i)
    def __len__(self):return 816 if self.stage=='A' else 380
    def __iter__(self):
        g=self.generator;indices=[] if self.stage=='A' else list(self.full)
        keys=sorted(self.pools,key=str)
        for _ in range(816 if self.stage=='A' else 190):
            key=keys[int(torch.randint(len(keys),(1,),generator=g))];pool=self.pools[key]
            indices.append(pool[int(torch.randint(len(pool),(1,),generator=g))])
        order=torch.randperm(len(indices),generator=g).tolist()
        return iter([indices[i] for i in order])

class Trainer(CommonTrainer):
    def manifest(self):return read_json(self.save_dir/'run_manifest.json')
    def get_model(self,cfg=None,weights=None,verbose=True):
        # BaseTrainer normally builds a new model then shape-matches weights. Preserve our audited complete initialization.
        assert weights is not None,'V3 must start from an audited local initialization'
        model=copy.deepcopy(weights).float();assert model.model[-1].nc==self.data['nc']
        model.names=self.data['names'];return model
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        m=self.manifest()
        if mode=='train':rows=read_jsonl(REPORT/(f"{m['arm']}_stageA.jsonl" if m['stage']=='A' else 'stageB.jsonl'))
        elif m['stage']=='A':rows=read_jsonl(REPORT/f"{m['arm']}_stageA.jsonl")[:1]
        else:
            coco=read_json(DATA/'coco/val.json');gts=gt_by_image(coco);rows=[]
            for im in coco['images']:
                win=[0,0,im['width'],im['height']];labels,_=clipped_targets(gts[im['id']],win)
                rows.append(dict(id=f"val_{im['id']}",kind='full',tile_size=0,parent_image_id=im['id'],window=win,annotations=labels,source=str(DATA/im['file_name'])))
        ds=Dataset(rows,img_path='virtual',imgsz=self.args.imgsz,cache=False,augment=mode=='train',hyp=self.args,rect=False,batch_size=batch_size if mode=='train' else 1,stride=32,data=self.data,task='detect')
        generator=torch.Generator().manual_seed(self.args.seed)
        return InfiniteDataLoader(ds,batch_size=batch_size if mode=='train' else 1,sampler=Sampler(rows,generator,m['stage']) if mode=='train' else None,num_workers=0,collate_fn=ds.collate_fn,generator=generator,pin_memory=True)
    def validate(self):
        m=self.manifest();start=time.perf_counter()
        if m['stage']=='A':
            # Fixed-epoch stage; no validation labels or checkpoint selection. Increasing bookkeeping score makes last==best.
            metrics=dict(stage='A',monitor='fixed_epochs_no_validation',epoch=self.epoch+1);records=[];fitness=float(self.epoch+1)
            reported={'common/fixed_epoch':fitness}
        else:
            cfg=read_json(CONFIG/'protocol.json');path=self.save_dir/'validation_model.pt'
            torch.save(dict(model=copy.deepcopy(self.ema.ema).half().cpu(),ema=None,train_args=vars(self.args),epoch=self.epoch,version=__import__('ultralytics').__version__),path)
            predictor=Predictor(path,cfg['validation_profile']);coco=read_json(DATA/'coco/val.json');records=[]
            for im in coco['images']:
                if time.monotonic()>self.v3_deadline-10:raise TimeoutError('V3 GPU budget boundary during evaluation; retain last completed epoch')
                records.append(predictor.predict(im)[0])
            metrics=coco_metrics(coco,validate_predictions(coco,records,500),500)
            del predictor;gc.collect();torch.cuda.empty_cache();path.unlink()
            fitness=metrics['AP50_95'];reported={'common/AP_primary':fitness,'common/AP50':metrics['AP50']}
        self.validator.records=records;self.validator.common_metrics=metrics;self.validator.common_validation_seconds=time.perf_counter()-start
        if self.best_fitness is None or fitness>self.best_fitness:self.best_fitness=fitness
        print(now(),'V3',m['arm'],m['stage'],'epoch',self.epoch+1,'monitor',fitness,flush=True)
        return reported,fitness
    def optimizer_step(self):
        super().optimizer_step();self.v3_optimizer_steps=getattr(self,'v3_optimizer_steps',0)+1
    def save_model(self):
        result=super().save_model();(self.wdir/'resume.pt').replace(self.last)
        progress=read_json(self.save_dir/'progress.json');progress.update(stage=self.manifest()['stage'],optimizer_steps=getattr(self,'v3_optimizer_steps',0),elapsed_seconds=time.monotonic()-self.v3_started,epoch_seconds=time.monotonic()-self.v3_epoch_started)
        if progress['stage']=='A':progress.pop('AP_primary',None);progress['monitor']='fixed_epochs_no_validation'
        assert all(np.isfinite(v) for v in progress['loss'].values()),'Non-finite training loss'
        write_json(self.save_dir/'progress.json',progress)
        write_json(self.save_dir/f'epoch_stats_{self.epoch+1}.json',progress)
        storage_gate(.3)
        return result
    def resume_training(self,ckpt):
        super().resume_training(ckpt)
        if ckpt is not None and self.resume:
            p=self.save_dir/'progress.json';self.v3_optimizer_steps=read_json(p).get('optimizer_steps',0) if p.exists() else 0

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['C0','A1'],required=True);p.add_argument('--stage',choices=['A','B'],required=True)
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--mode',choices=['pilot','full'],default='full')
    p.add_argument('--previous');p.add_argument('--resume',action='store_true');p.add_argument('--pause-after-one',action='store_true');a=p.parse_args()
    cfg=read_json(CONFIG/'protocol.json');assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['sha256']
    assert sha(WEIGHTS)==cfg['weights_sha256']
    for path,digest in cfg['data_hashes'].items():assert sha(path)==digest
    source_rows=read_jsonl(REPORT/(f'{a.arm}_stageA.jsonl' if a.stage=='A' else 'stageB.jsonl'))
    expected_sources={r['source']:r['source_sha256'] for r in source_rows}
    for source,digest in expected_sources.items():assert sha(source)==digest,f'Source image changed: {source}'
    if a.mode=='full':
        pilot=read_json(REPORT/'pilot.json');assert pilot['status']=='PASS'
        for code,digest in pilot['training_code_hashes'].items():assert sha(code)==digest,'Training implementation changed after pilot freeze'
        assert sha(REPORT/'adapter_label_policy.json')==pilot['label_integrity_policy_sha256']
    if a.seed!=42:assert read_json(REPORT/'seed42_decision.json')['confirmation_enabled']
    rid=f'skin_multicondition_v3_{a.arm}_s{a.seed}_{a.stage}_{a.mode}';run=RUNS/rid;path=run/'run_manifest.json'
    if not a.resume:
        assert not run.exists(),'Never overwrite a V3 run'
        run.mkdir(parents=True);initial=run/'initial.pt'
        initialize(a.stage,a.seed,Path(a.previous) if a.previous else None,initial)
        if a.stage=='A' and a.mode=='full':
            other=RUNS/f"skin_multicondition_v3_{'A1' if a.arm=='C0' else 'C0'}_s{a.seed}_A_full"/'initial.pt'
            if other.exists():
                left=YOLO(str(initial)).model.state_dict();right=YOLO(str(other)).model.state_dict()
                assert left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left),'Paired stageA initial tensors must be identical'
                write_json(run/'paired_initialization_parity.json',dict(status='PASS',other=str(other),all_tensors_identical=True))
        m=dict(at=now(),run_id=rid,arm=a.arm,stage=a.stage,seed=a.seed,mode=a.mode,status='INITIALIZED',protocol_sha256=sha(CONFIG/'protocol.json'),initial_weights=str(initial),initial_sha256=sha(initial),resume_history=[],exceptions=[],code_hashes={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'scripts/skin_multicondition_v3').glob('*.py')})
    else:
        m=read_json(path);assert m['status'] in ['RUNNING','FAILED','INTERRUPTED','BUDGET_STOP'];assert m['protocol_sha256']==sha(CONFIG/'protocol.json')
        last=run/'weights/last.pt'
        if last.exists():m['resume_history'].append(dict(at=now(),checkpoint_sha256=sha(last)))
        else:
            assert not list(run.glob('epoch_stats_*.json')),'No last checkpoint after a completed epoch'
            assert sha(m['initial_weights'])==m['initial_sha256']
            m['resume_history'].append(dict(at=now(),kind='technical_retry_before_first_completed_epoch',initial_sha256=m['initial_sha256']))
    m.update(status='RUNNING',pid=os.getpid(),execution_code_hashes={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'scripts/skin_multicondition_v3').glob('*.py')});write_json(path,m)
    # Pilot keeps the full-run scheduler horizon. It is stopped by callback after two epochs.
    settings=dict(cfg['augmentation']);settings.update(data=str(CONFIG/f"data_{a.stage}.yaml"),project=str(RUNS),name=rid,exist_ok=True,
        device='0',seed=a.seed,epochs=15 if a.stage=='A' else 30,patience=0 if a.stage=='A' else 8,lr0=.0001,
        plots=False,workers=0,max_det=2000,batch=cfg['micro_batch'],nbs=8,save=True,val=True,save_period=-1,cache=False)
    try:
        with gpu_session(rid) as deadline:
            torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            do_resume=a.resume and (run/'weights/last.pt').exists()
            weight=run/'weights/last.pt' if do_resume else Path(m['initial_weights']);model=YOLO(str(weight))
            def setup(t):
                t.v3_deadline=deadline;t.v3_started=start
                # Prevent automatic AMP check downloading an unrelated model; torch AMP exercised by the pilot itself.
                assert t.model.model[-1].nc==(1 if a.stage=='A' else 8)
            def batch_check(t):
                if time.monotonic()>deadline-120:raise TimeoutError('V3 budget: retain last completed epoch for resume')
            def epoch_start(t):t.v3_epoch_started=time.monotonic()
            def stop_pilot(t):
                if a.pause_after_one and t.epoch==0:raise KeyboardInterrupt('Planned V3 epoch-boundary resume test')
                if a.mode=='pilot' and t.epoch>=1:t.stop=True
            model.add_callback('on_pretrain_routine_end',setup);model.add_callback('on_train_epoch_start',epoch_start);model.add_callback('on_train_batch_start',batch_check);model.add_callback('on_model_save',stop_pilot)
            # Use installed local check code but bypass its optional pretrained download. Actual AMP finite losses are mandatory.
            import ultralytics.engine.trainer as trainer_module
            original_amp=trainer_module.check_amp;trainer_module.check_amp=lambda model:True
            try:
                if do_resume:model.train(trainer=Trainer,resume=str(weight))
                else:model.train(trainer=Trainer,**settings)
            finally:trainer_module.check_amp=original_amp
            hist=[read_json(f) for f in run.glob('epoch_stats_*.json')];hist.sort(key=lambda r:r['epoch'])
            if a.mode=='pilot':assert len(hist)==2
            if a.stage=='A' and a.mode=='full':assert len(hist)==15
            best=max([dict(read_json(f),epoch=int(f.stem.split('_')[-1])) for f in run.glob('val_epoch_*.json')],key=lambda r:(r.get('AP50_95',r['epoch']),-r['epoch']))
            m.update(status='COMPLETE',actual_epochs=len(hist),optimizer_steps=hist[-1]['optimizer_steps'],best_epoch=best['epoch'],best_AP500=best.get('AP50_95'),peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,session_seconds=time.monotonic()-start,checkpoints={f.name:sha(f) for f in (run/'weights').glob('*.pt')})
    except KeyboardInterrupt:m['status']='INTERRUPTED';raise
    except TimeoutError:m['status']='BUDGET_STOP';raise
    except Exception:
        m['status']='FAILED';m['exceptions'].append(dict(at=now(),traceback=traceback.format_exc()));raise
    finally:
        m['updated_at']=now();write_json(path,m);print('V3 RUN',rid,m['status'],flush=True)

if __name__=='__main__':main()
