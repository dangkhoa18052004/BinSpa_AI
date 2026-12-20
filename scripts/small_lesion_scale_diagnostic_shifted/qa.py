"""Actual project loader geometry QA, also valid for an insufficient-coverage stop."""
from collections import Counter
import hashlib,math
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
from .common import *
from scripts.skin_multicondition_v4.data import Dataset,settings

class LocalDataset(Dataset):
 def get_img_files(self,img_path):return [str(RD/'virtual_names'/f"{r['id']}.jpg") for r in self.rows]

def main():
 torch.set_num_threads(4);manifest=read_json(RD/'paired_manifest.json');pairs=manifest['pairs'];rows=[p[arm] for p in pairs for arm in ['A','B']];args=settings()
 for k in ['hsv_h','hsv_s','hsv_v','fliplr','flipud','mosaic','mixup','copy_paste','scale','translate','degrees','shear','perspective']:setattr(args,k,0.)
 ds=LocalDataset(rows,img_path='virtual',imgsz=1280,cache=False,augment=False,hyp=args,rect=False,batch_size=2,stride=32,data={'names':dict(enumerate(LABELS)),'nc':8,'channels':3},task='detect')
 with session('cpu','tensor_QA') as deadline:
  task(4,'IN_PROGRESS','Actual V4/D1 loader, no augmentation, A/B source crops')
  cache=[];geometry=[];issues=[];side={};exif=[];border=[];source_counts=Counter()
  for n,row in enumerate(rows):
   assert time.monotonic()<deadline
   assert sha(row['source'])==row['source_sha256']
   im=Image.open(row['source']);exif.append(dict(parent_id=row['parent_image_id'],EXIF_orientation=im.getexif().get(274,1),decoded_size=ImageOps.exif_transpose(im).size))
   item=ds.sample(n,2026);assert item['img'].shape==(3,1280,1280)
   assert item['ann_id'].tolist()==[a['annotation_id'] for a in row['annotations']]
   assert item['cls'].flatten().long().tolist()==[a['class_id'] for a in row['annotations']]
   win=row['window'];cw,ch=win[2]-win[0],win[3]-win[1];scale=1280/max(cw,ch);resized_w=min(math.ceil(cw*scale),1280);resized_h=min(math.ceil(ch*scale),1280);padx=(1280-resized_w)//2;pady=(1280-resized_h)//2
   # Dataset normalizes against crop then denormalizes to actual ceil-resized dimensions.
   sx=resized_w/cw;sy=resized_h/ch
   boxes=item['bboxes'].numpy()*1280;xyxy=np.c_[boxes[:,:2]-boxes[:,2:]/2,boxes[:,:2]+boxes[:,2:]/2]
   for a,box in zip(row['annotations'],xyxy):
    original=np.array(a['tile_box']);recovered=(box-np.array([padx,pady,padx,pady]))/np.array([sx,sy,sx,sy]);error=float(np.max(np.abs(original-recovered)))
    assert error<=.1,(row['id'],a['annotation_id'],error)
    w,h=box[2]-box[0],box[3]-box[1];ss=math.sqrt((a['original_box'][2]-a['original_box'][0])*(a['original_box'][3]-a['original_box'][1]));arm='A' if n%2==0 else 'B';pid=n//2;side[(pid,arm,a['annotation_id'])]=float(math.sqrt(w*h))
    geometry.append(dict(pair_id=pid,arm=arm,parent_id=row['parent_image_id'],annotation_id=a['annotation_id'],class_id=a['class_id'],window=win,source_box=a['original_box'],visible_fraction=a['retained_fraction'],tensor_box=box.tolist(),tensor_width=float(w),tensor_height=float(h),tensor_side=math.sqrt(w*h),scale_x=sx,scale_y=sy,pad_x=padx,pad_y=pady,source_side=ss,upsampled=sx>1 or sy>1,roundtrip_max_source_px=error))
    if a['retained_fraction']<1-1e-8:border.append(dict(pair_id=pid,arm=arm,annotation_id=a['annotation_id'],visible_fraction=a['retained_fraction'],reason='intersecting label retained according to >=.5 border policy'))
    source_counts[a['annotation_id']]+=1
   cache.append({k:item[k] for k in ['img','cls','bboxes','ann_id']})
  tiny=set();gains=[]
  for t in manifest['canonical_targets']:
   a=side[(t['pair_id'],'A',t['annotation_id'])];b=side[(t['pair_id'],'B',t['annotation_id'])];assert (a<8)==t['tiny_A'];assert b/a>=1.5;gains.append(b/a)
   if a<8:tiny.add(t['annotation_id'])
  assert len(tiny)==read_json(RD/'coverage.json')['counts']['tiny']
  torch.save(cache,UD/'paired_tensors_uint8.pt');tensorhash=sha(UD/'paired_tensors_uint8.pt');jsonl(RD/'actual_tensor_geometry.jsonl',geometry);jsonl(RD/'border_labels.jsonl',border)
  write_json(RD/'tensor_manifest.json',dict(at=now(),path=str(UD/'paired_tensors_uint8.pt'),sha256=tensorhash,views=len(cache),dtype='uint8 RGB',normalize_at_forward='float()/255',target_tensor_hashes=[{k:hashlib.sha256(it[k].numpy().tobytes()).hexdigest() for k in it} for it in cache],source_read='original source per window, not tensor A resized again',annotations_retained=True,annotation_exposures={str(k):v for k,v in source_counts.items()}))
  groups=[sorted(pairs,key=lambda p:(-sum(t['tiny_A'] for t in p['canonical_targets']),p['pair_id']))[:4],sorted([p for p in pairs if any(t['class_id']==4 for t in p['canonical_targets'])],key=lambda p:p['pair_id'])[:4],sorted([p for p in pairs if any(t['class_id'] in [6,7] for t in p['canonical_targets'])],key=lambda p:p['pair_id'])[:4]]
  panel=[]
  for group in groups:
   for p in group:
    if p['pair_id'] not in panel:panel.append(p['pair_id'])
  panel=(panel+[p['pair_id'] for p in pairs if p['pair_id'] not in panel])[:12];out=RD/'visual_panel';out.mkdir(exist_ok=True)
  for pid in panel:
   p=pairs[pid];pic=ImageOps.exif_transpose(Image.open(p['A']['source'])).convert('RGB');d=ImageDraw.Draw(pic);d.rectangle(p['A']['window'],outline='orange',width=8);d.rectangle(p['B']['window'],outline='lime',width=8);pic.thumbnail((500,500));pic.save(out/f'{pid:02}_source.jpg')
   for offset,arm in enumerate(['A','B']):
    item=cache[2*pid+offset];pic=Image.fromarray(item['img'].permute(1,2,0).numpy());d=ImageDraw.Draw(pic)
    for box,aid in zip(item['bboxes'].tolist(),item['ann_id'].tolist()):
     x,y,w,h=box;isprimary=any(t['annotation_id']==aid and t['tiny_A'] for t in p['canonical_targets']);d.rectangle([(x-w/2)*1280,(y-h/2)*1280,(x+w/2)*1280,(y+h/2)*1280],outline='red' if isprimary else 'cyan',width=2)
    pic.resize((500,500)).save(out/f'{pid:02}_{arm}.jpg')
  for page in range(4):
   sheet=Image.new('RGB',(1500,1560),'#222222');d=ImageDraw.Draw(sheet)
   for j,pid in enumerate(panel[page*3:page*3+3]):
    for col,view in enumerate(['source','A','B']):
     pic=Image.open(out/f'{pid:02}_{view}.jpg');sheet.paste(pic,(col*500,j*520));d.text((col*500,j*520+501),f'pair{pid} {view}',fill='white')
   sheet.save(out/f'contact_{page}.jpg')
  write_json(RD/'panel_manifest.json',dict(at=now(),pairs=panel,rule='4 richest canonical tiny +4 first nodule +4 first scar, de-duplicate then stable fill',overlaps=len([p for group in groups for p in group])-len({p['pair_id'] for group in groups for p in group}),prediction_used=False))
  write_json(RD/'geometry_checks.json',dict(at=now(),status='PASS',views=len(cache),canonical_tiny_unique=len(tiny),roundtrip_max_source_px=max(g['roundtrip_max_source_px'] for g in geometry),scale_gain_min=min(gains),scale_gain_max=max(gains),EXIF=exif,all_targets_preserved=True,canonical_intact_both=True,all_eight_classes_unchanged=True,border_label_occurrences=len(border),same_original_source=True,tensor_sha256=tensorhash,manually_viewed=False))
  task(4,'IN_PROGRESS','geometry_checks.json PASS; actual tensors cached;12-pair panel awaiting direct review')
  print('QA PASS',len(cache),'views',len(tiny),'unique tiny',storage(),flush=True)
if __name__=='__main__':main()
