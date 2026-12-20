"""Real GPU HTTP parity for40images x3seeds; fixed full-fit thresholds, warm latency.

Reference raw caches are used only for comparisons, never for server inference.
Use localhost only and no test45. No search/calibration during this validation.
"""
import io
import subprocess
import urllib.error
import urllib.request
import uuid
import numpy as np
from PIL import Image,ImageOps
from .common import *
from scripts.post_pilot_inference_audit_v1.engine import unpack
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

URL='http://127.0.0.1:8012'

def post(data,s,filename='image.jpg'):
    boundary='c3demo'+uuid.uuid4().hex
    body=(f'--{boundary}\r\nContent-Disposition: form-data; name="seed"\r\n\r\n{s}\r\n'
          f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\nContent-Type: image/jpeg\r\n\r\n').encode()+data+f'\r\n--{boundary}--\r\n'.encode()
    req=urllib.request.Request(URL+'/api/analyze',data=body,headers={'Content-Type':'multipart/form-data; boundary='+boundary})
    t=time.perf_counter()
    with urllib.request.urlopen(req,timeout=240) as response:result=json.load(response)
    return result,(time.perf_counter()-t)*1000

def compare(actual,reference):
    assert len(actual)==len(reference),(len(actual),len(reference))
    boxdiff=scorediff=0.
    for a,b in zip(actual,reference):
        assert a['class_id']==b['class_id'] and a['source']==b['source'] and a['tile_id']==b['tile_id']
        bd=float(np.max(np.abs(np.array(a['bbox_xyxy'])-np.array(b['bbox_xyxy']))));sd=abs(a['score']-b['detector_score'])
        boxdiff=max(boxdiff,bd);scorediff=max(scorediff,sd)
        assert bd<=1e-4 and sd<=1e-6,(bd,sd,a,b)
    return boxdiff,scorediff

def main():
    assert not (RF/'online_parity.json').exists()
    bundle=read_json(CF/'bundle.json');coco=read_json(DATA/'coco/val.json');images=sorted(coco['images'],key=lambda r:r['id'])
    assert len(images)==40
    t=time.perf_counter();ct=time.process_time();comparisons=[];latencies=[];cold=[];pixels=[]
    environment=dict(at=now(),nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),
        background_GPU_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True))
    # Validate byte decode before comparing online against historical cache.
    for im in images:
        path=DATA/im['file_name'];reference=read_bgr(path)
        with Image.open(path) as p:decoded=np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(p).convert('RGB'))[:,:,::-1])
        assert np.array_equal(reference,decoded),('PIL/OpenCV pixel mismatch',im['id'])
        pixels.append(dict(image_id=im['id'],same_decoded_pixels=True))
    for s in SEEDS:
        entry=bundle['models'][str(s)];theta=entry['thresholds'];records={r['image_id']:r for r in read_jsonl(research_records(s))}
        first=DATA/images[0]['file_name'];data=first.read_bytes()
        try:warm,_=post(data,s)
        except urllib.error.HTTPError as ex:
            print('HTTP_ERROR',ex.code,ex.read().decode('utf8'),flush=True);raise
        cold.append(dict(seed=s,**warm['timing']))
        second,_=post(data,s)
        assert second['timing']['model_load_ms']==0
        for im in images:
            iid=im['id'];payload=(DATA/im['file_name']).read_bytes();result,wall=post(payload,s)
            assert result['seed']==s and result['research_only'] and result['threshold_profile']=='FULL_VAL40_T1_NEW_IMAGE_RESEARCH'
            assert result['thresholds']==theta and result['threshold_fit_images']==40 and result['threshold_held_images']==0
            assert result['timing']['model_load_ms']==0
            ref=[p for p in records[iid]['predictions'] if p['detector_score']>=theta[p['class_id']]]
            bd,sd=compare(result['predictions'],ref)
            assert result['selector']['selected']<=500 and result['selector']['bypasses_shared_cap2000']
            assert result['selector']['quota_B0']==63 and result['selector']['quota_main']==437
            assert result['passes']['NB2']==result['passes']['B0']
            expected_nodule=sum(p['class_id']==4 for p in ref);assert result['counts']['nodule']==expected_nodule
            comparisons.append(dict(seed=s,image_id=iid,predictions=len(ref),box_max_abs=bd,score_max_abs=sd,
                class_source_tile_order_exact=True,nodule_matches_reference=True,status='PASS'))
            latencies.append(dict(seed=s,image_id=iid,inference_ms=result['timing']['inference_ms'],HTTP_total_ms=wall,
                server_total_ms=result['timing']['total_ms'],peak_reserved_GiB=result['VRAM']['peak_reserved_bytes']/2**30,
                peak_allocated_GiB=result['VRAM']['peak_allocated_bytes']/2**30,passes_NB2=result['passes']['NB2'],passes_B0=result['passes']['B0']))
            if len([r for r in comparisons if r['seed']==s])%10==0:print('ONLINE_PARITY',s,'images',sum(r['seed']==s for r in comparisons),'PASS',flush=True)
        print('SEED_PARITY_COMPLETE',s,flush=True)
    stats={}
    for s in SEEDS:
        rr=[r for r in latencies if r['seed']==s];stats[s]=dict(images=40,warmups=2,
            inference_p50_ms=float(np.median([r['inference_ms'] for r in rr])),inference_p95_ms=float(np.quantile([r['inference_ms'] for r in rr],.95)),
            HTTP_p50_ms=float(np.median([r['HTTP_total_ms'] for r in rr])),HTTP_p95_ms=float(np.quantile([r['HTTP_total_ms'] for r in rr],.95)),
            peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in rr),peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in rr))
    write_csv(RF/'parity_by_image.csv',comparisons,list(comparisons[0]));write_csv(RF/'latency_by_image.csv',latencies,list(latencies[0]))
    write_json(RF/'online_parity.json',dict(at=now(),status='PASS',images_per_seed=40,seeds=SEEDS,comparisons=120,scope='HTTP upload onlineB0+RFDETR vs frozenS1+sameFULLT1',
        tolerances=dict(box_atol=1e-4,score_atol=1e-6,classes_sources_tiles_order='exact'),
        max_box_abs=max(r['box_max_abs'] for r in comparisons),max_score_abs=max(r['score_max_abs'] for r in comparisons),
        decoded_pixels='PIL EXIF-oriented equals historical OpenCV onall40',no_heldfold_thresholds=True,all_nodule_outputs_match=True,protected=protect()))
    write_json(RF/'latency.json',dict(at=now(),status='MEASURED',seeds=stats,cold_load=cold,
        method='oneGPU/oneHTTP request at a time,2warmup images perseed thenall40,onlinebothdetectors+NMS/S1/fullT1,serverdecode/preview andHTTP totals separate',
        includes_B0_online=True,uses_validation_B0_cache_for_serving=False,wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,
        environment=environment,note='hardware-specific development measurement with observed background apps unchanged; not clinical quality or realtime SLA; first/model switch includes separate load time'))
    print('ONLINE_PARITY_AND_LATENCY_PASS',120,stats,flush=True)

if __name__=='__main__':main()
