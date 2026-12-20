"""Freeze the2x2 design and all source provenance before candidate metrics."""
import ast
import subprocess
import importlib.metadata as md
from .common import *
from scripts.c3_nb2_b0_nodule_v1.common import RAW_DIRS

def main():
    assert not RF.exists(),'round exists; never overwrite prior evidence'
    for d in [CF,RF,CODE]:d.mkdir(parents=True,exist_ok=True)
    with session('prepare_and_protocol_lock') as check:
        for p in CODE.glob('*.py'):ast.parse(p.read_text('utf8'))
        request=(Path.home()/'.codex'/'attachments'/'30abbaaa-acfd-492e-8974-4f7d87c18505'/'Pasted text.txt')
        (CF/'user_request.txt').write_bytes(request.read_bytes())
        old=read_json(OLD/'metrics.json');prior=read_json(OLD/'decision.json');assert prior['status']=='ROUTING_GAIN_BUT_SYSTEM_TRADEOFF'
        assert read_json(NB/'decision.json')['status']=='TRADEOFF'
        coco=read_json(DATA/'coco/val.json');ids=sorted(i['id'] for i in coco['images']);folds=read_json(FOLDS)['folds']
        assert len(ids)==40 and len(folds)==8 and sorted(i for f in folds for i in f['held_ids'])==ids
        assert all(len(f['fit_ids'])==35 and len(f['held_ids'])==5 and not set(f['fit_ids'])&set(f['held_ids']) for f in folds)
        prior_protocol=read_json(ROOT/'configs/c3_nb2_b0_nodule_v1/protocol.json');expected=prior_protocol['raw_source_hashes'];raw={};missing=[]
        for source,folder in RAW_DIRS.items():
            for iid in ids:
                p=folder/f'{iid}.npz';name=p.relative_to(ROOT).as_posix()
                if not p.exists():missing.append(name);continue
                raw[name]=sha(p);assert raw[name]==expected[name],name
        known=dict(post_validation_design=True,prior_decision=prior,prior_C3=old['metrics']['C3'],prior_C2_control=old['metrics']['C2_control'],
            prior_C2_historical=old['metrics']['C2_historical'],prior_NB2_control=old['metrics']['NB2_control'],
            prior_nodule_audit=read_json(OLD/'nodule_summary.json'),prior_papule_decomposition='C3 round: relative to NB2_control,33 papule TP loss came from refit at unchanged prediction operating sets',
            source='all prior outcomes disclosed,including known lost nodule; no annotation/image is a selector input or special target')
        protocol=dict(at=now(),version=VERSION,request_sha256=sha(request),main_policy='S1T1',systems=['C3','C2'],policies=POLICIES,
            routing=dict(C3=dict(primary='NB2',primary_classes=[0,1,2,3,5,6,7],B0=[4]),C2=dict(primary='FT2',primary_classes=[0,1,2,3,5,6],B0=[4,7])),
            known_before_design=known,raw_hashes=raw,checkpoints_metadata_only=prior_protocol['checkpoints_by_metadata'],
            no_train_inference_checkpoint_load=True,GPU_seconds=0,
            selector=dict(common='same raw P0 full+1920 overlap25%,native decoder/floor.001/remap/clip,class-aware NMS.70,proposal identity(source,raw_index),historical NMS ties',
                S0='unmodified global cap2000 then stable top500',
                S1='FULL after-NMS proposals,bypass globalcap2000:initial B0quota=ceil(500*B0classes/8),primary remainder;unused capacity moves to other source;select by unmodified score',
                quotas=dict(C3=dict(B0=63,NB2=437),C2=dict(B0=125,FT2=375)),
                ties='stable descending score preserving historical NMS order,including within each source and redistribution',
                output='<=500 unique identities; final order same stable globalscore/NMS order; never operating threshold before selection',
                no_GT_input=True,no_rescaling=True,no_quota_sweep=True),
            thresholds=dict(fixed_class4='C2 historical threshold of current fold,for both systems/all4policies',free_classes=[0,1,2,3,5,6,7],
                T0='unmodified validated nb2 evaluate_01.search,provenance OUT bound to this round only',
                T1='same J/base objective and grids/initials/budget/ties; add fit-only hard constraints; combined feasibility retains original base constraints AND added constraints',
                reference='C2 historical S0-selector predictions evaluated ONLY on current35 fit IDs with the threshold vector from THIS fold,not each fit image own held-fold threshold',
                added_constraints=dict(recall_nodule='>=reference',recall_hypertrophic='>=reference',other_class_recall='>=reference-.02',total_precision='>=reference',FP_per_image='<=reference'),
                feasible_rank='combined feasibility first,least sum(normalized original+added violations),then unchanged J,macro recall,tiny recall,lowerFP/image,lower canonical thresholds',
                normalization=dict(recall=.01,precision=.01,FP='max(1,.05*referenceFP/image)'),epsilon=EPS,
                no_feasible='NO_FEASIBLE_POINT_FOUND_WITH_LOCKED_SEARCH;least-violation point is descriptive only;no nonexistence claim from heuristic',
                no_GT='class recall constraint omitted with explicit unsupported status;free threshold grid .25 per historical rule;fixed nodule stays fixed;total fitGT0 is technical failure',
                no_predictions='legacy precision0,recall0 for supported class;total precision0 andFP0;reference no-prediction targets use same definitions',
                grid='same T0 fit-score65quantiles +.001/1/F1/starts,max70/class;nodule singleton;T1 reads exact T0 grids and6initial vectors,never its optimum as extra start',
                budget='6starts x6rounds,canonical8coordinates,max21000 evaluations/fit;no expansion after held',
                full40='one full fit per system/policy solely for unchanged4-part legacy gate;never enters primary decision'),
            folds=dict(path=FOLDS.relative_to(ROOT).as_posix(),sha256=sha(FOLDS),fit=35,held=5,count=8),
            scopes=dict(VAL40='primary merged-held40',VAL38='remove155/86 from held,no refit,not independent'),
            AP='pre-threshold selected<=500 outputs;same selector must give identical AP underT0/T1;S0 control AP reused only after exact reproduction',
            decision=dict(main_policy_fixed='S1T1,never replaced by best auxiliary cell',epsilon=EPS,
                confirmation=dict(references=['C2_S1T1','C2_historical'],recall_delta_min=.01,tiny_delta_min=.02,precision_delta_min=0,FP_per_image_delta_max=0,AP50_95_delta_min=0,
                    protected=[4,7],protected_TP_delta_min=0,protected_precision_delta_min=-.02,other_per_class_recall_delta_min=-.02,VAL38_recall_tiny='bothstrictlypositive',
                    require_all8_fit_folds_feasible_for='bothC3S1T1 andC2S1T1;no missing/undefined required metric'),
                partial_gain='if main not promising:main noduleTP orpapuleTP increases vsC3historical,OR (overall recall ortiny improves with totalprecision notlower andFP/image nothigher).Pure classFP redistribution/precision/AP-only gain does not qualify.',
                matrix=[['INSUFFICIENT_CACHE','required raw absent'],['TECHNICAL_FAILURE','integrity/reproduction/algorithm/numerical failure'],
                    ['PROMISING_FOR_CONFIRMATION','main meets ALL goals against bothrefs and all8folds feasible for bothmain systems'],
                    ['INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF','not promising and predeclared partial main target gain;infeasible folds remain descriptive/not a passing configuration'],
                    ['NO_USEFUL_GAIN','valid remaining cases']],
                auxiliary='report each cell against corresponding C2 and C2historical,exploratory only;never promote over main'),
            analysis=dict(nodule='allB0 source boxes before/afterselector,per-image TP/FP andGT identity changes,no special annotation target',
                papule='2x2 separate selector/threshold effects andFP cost;compare C2 and prior NB2_control;do not attribute whole model gap to threshold',
                tiny='unchanged size_bin lt8px,GT gains/losses by class,no new crop/resolution/bin',
                interaction='joint-minus-two main effects,not assumed independent',
                bounds='scorefloor.001 threshold-prefix TP bound at fullNMS and each selector for papule/tiny;fixed nodule count below fitanchor flagged immutable for that selector.Only fixed-policy/matcher bounds,no architecture impossibility claim;no extra operating candidates'),
            legacy='unchanged gate function and B0deployed/full-refit/held-refit anchors,reported separately',
            latency='GPU0,fullsystem NOT_MEASURED;CPU selection timings only;oldNB2system2.31s not a new measurement',
            budget=LIMITS,preserve_old_C3_conclusion=True,no_routing_or_model_change=True,no_test45=True,no_serving_deploy_commit_push=True,no_delete=True)
        write_json(CF/'protocol.json',protocol)
        hashes=dict(raw)
        hashes.update(read_json(OLD/'protected_files.json')['hashes'])
        for folder in [OLD,ROOT/'configs/c3_nb2_b0_nodule_v1',ROOT/'scripts/c3_nb2_b0_nodule_v1']:
            for p in folder.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        for p in CODE.glob('*.py'):hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        for p in [CF/'protocol.json',CF/'user_request.txt',FOLDS,DATA/'coco/val.json']:
            hashes[p.relative_to(ROOT).as_posix()]=sha(p)
        modified=subprocess.check_output(['git','ls-files','-m'],cwd=ROOT,text=True).splitlines();user={p:sha(ROOT/p) for p in modified};hashes.update(user)
        for p in missing:hashes.pop(p,None)
        write_json(RF/'protected_files.json',dict(at=now(),hashes={p:h for p,h in hashes.items() if VERSION not in p},user_modified=user))
        lock=dict(at=now(),status='LOCKED',protocol_sha256=sha(CF/'protocol.json'),hashes=hashes,missing_raw=missing,
            packages={k:md.version(k) for k in ['torch','torchvision','numpy','pycocotools']},git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
        lock['content_sha256']=digest(lock);write_json(RF/'protocol_lock.json',lock)
        if missing:write_json(RF/'decision.json',dict(status='INSUFFICIENT_CACHE',missing=missing,quality_verdict=None))
        check();print('LOCKED',len(raw),'raw files,missing',len(missing),flush=True)

if __name__=='__main__':main()
