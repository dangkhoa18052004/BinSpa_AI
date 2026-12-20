from collections import OrderedDict
import math
import cv2
import numpy as np
import torch
from .common import *
from scripts.skin_multicondition_v4.data import Dataset,settings
from scripts.skin_multicondition_v1.recall_recovery import read_bgr

class LocalDataset(Dataset):
    def get_img_files(self,img_path):return [str(RD/'virtual_names'/f"{r['id']}.jpg") for r in self.rows]
    def load_image(self,i,rect_mode=True,resize_short=False):
        row=self.rows[i]
        if getattr(self,'_source',None)!=row['source']:self._pixels=read_bgr(row['source']);self._source=row['source']
        x,y,xx,yy=row['window'];crop=self._pixels[y:yy,x:xx];h,w=crop.shape[:2];ratio=1280/max(h,w)
        resized=cv2.resize(crop,(min(math.ceil(w*ratio),1280),min(math.ceil(h*ratio),1280)),interpolation=cv2.INTER_LINEAR) if ratio!=1 else crop.copy()
        return resized,(h,w),resized.shape[:2]

class TensorStore:
    def __init__(self):
        self.meta=torch.load(UD/'tensors/metadata.pt',weights_only=False);self.maps=OrderedDict()
    def __getitem__(self,i):
        m=self.meta[i];path=m['cache_path']
        if path not in self.maps:
            self.maps[path]=np.load(path,mmap_mode='r')
            if len(self.maps)>8:self.maps.popitem(last=False)
        self.maps.move_to_end(path)
        return dict(m,img=torch.from_numpy(np.array(self.maps[path][m['cache_index']],copy=True)))

def batch(store,indices):
    xs=[store[i] for i in indices]
    return dict(img=torch.stack([x['img'] for x in xs]).cuda().float()/255,cls=torch.cat([x['cls'] for x in xs]).cuda(),bboxes=torch.cat([x['bboxes'] for x in xs]).cuda(),batch_idx=torch.cat([torch.full((len(x['cls']),),j) for j,x in enumerate(xs)]).cuda())

def build():
    from PIL import Image,ImageDraw
    torch.set_num_threads(4);cv2.setNumThreads(4)
    assert not (UD/'tensors/metadata.pt').exists()
    with session('cpu','actual_tensor_cache_and_label_QA'):
        manifest=read_json(CD/'manifest.json');rows=manifest['views'];args=settings()
        for k in ['hsv_h','hsv_s','hsv_v','fliplr','flipud','mosaic','mixup','copy_paste','scale','translate','degrees','shear','perspective']:setattr(args,k,0.)
        ds=LocalDataset(rows,img_path='virtual',imgsz=1280,cache=False,augment=False,hyp=args,rect=False,batch_size=2,stride=32,data={'names':dict(enumerate(LABELS)),'nc':8,'channels':3},task='detect')
        root=UD/'tensors';root.mkdir(exist_ok=True);metadata=[];maps={};locations={};byparent={};max_error=0.;panels=[]
        for i,row in enumerate(rows):byparent.setdefault(row['parent_image_id'],[]).append(i)
        selected=sorted({p['pair_id'] for p in manifest['pairs'] if any(a['class_id'] in [4,7] for a in rows[p['A']]['annotations'])})[:8]
        selected_views={manifest['pairs'][p][a] for p in selected for a in ['A','B']}
        active_parent=None;arr=None;map_hashes={}
        for i,row in enumerate(rows):
            parent=row['parent_image_id']
            if active_parent!=parent:
                if arr is not None:arr.flush();del arr;map_hashes[str(path)]=sha(path)
                active_parent=parent;path=root/f'parent_{parent}.npy';arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(byparent[parent]),3,1280,1280));position=0
            item=ds.sample(i,2026);assert item['img'].shape==(3,1280,1280) and item['img'].dtype==torch.uint8
            assert item['ann_id'].tolist()==[a['annotation_id'] for a in row['annotations']]
            assert item['cls'].flatten().long().tolist()==[a['class_id'] for a in row['annotations']]
            win=row['window'];w,h=win[2]-win[0],win[3]-win[1];s=1280/max(w,h);rw=min(math.ceil(w*s),1280);rh=min(math.ceil(h*s),1280);px=(1280-rw)//2;py=(1280-rh)//2
            boxes=item['bboxes'].numpy()*1280;xyxy=np.c_[boxes[:,:2]-boxes[:,2:]/2,boxes[:,:2]+boxes[:,2:]/2]
            for a,box in zip(row['annotations'],xyxy):
                recovered=(box-np.array([px,py,px,py]))/np.array([rw/w,rh/h,rw/w,rh/h]);err=float(np.max(abs(recovered-np.array(a['tile_box']))));max_error=max(max_error,err);assert err<=.1
            assert torch.isfinite(item['bboxes']).all() and (item['bboxes'][:,2:]>0).all()
            arr[position]=item['img'].numpy();m={k:item[k] for k in ['cls','bboxes','ann_id']};m.update(cache_path=str(path),cache_index=position,parent_id=parent,sample_id=row['id']);metadata.append(m);position+=1
            if i in selected_views:
                pic=Image.fromarray(item['img'].permute(1,2,0).numpy());d=ImageDraw.Draw(pic)
                for a,b in zip(row['annotations'],xyxy):d.rectangle(b.tolist(),outline='red' if a['class_id']==4 else 'yellow' if a['class_id'] in [6,7] else 'cyan',width=2)
                pic=pic.resize((400,400));panels.append((i,pic))
            if (i+1)%200==0:print('TENSORS',i+1,'/',len(rows),flush=True)
        arr.flush();del arr;map_hashes[str(path)]=sha(path);torch.save(metadata,root/'metadata.pt')
        panelmap=dict(panels);paneldir=RD/'tensor_panel';paneldir.mkdir(exist_ok=True)
        for page in range(2):
            sheet=Image.new('RGB',(800,1680),'#222');d=ImageDraw.Draw(sheet)
            for j,pid in enumerate(selected[page*4:page*4+4]):
                pair=manifest['pairs'][pid]
                for col,arm in enumerate(['A','B']):sheet.paste(panelmap[pair[arm]],(col*400,j*420));d.text((col*400+5,j*420+401),f'pair{pid} parent{pair["parent_id"]} {arm}',fill='white')
            sheet.save(paneldir/f'contact_{page}.jpg')
        write_json(RD/'tensor_manifest.json',dict(at=now(),status='PASS',views=len(rows),cache_hashes=map_hashes,metadata_sha256=sha(root/'metadata.pt'),roundtrip_max_source_px=max_error,all_annotations_retained=True,RGB_uint8=True,normalization='float()/255',loader='original V4 Dataset without augmentation, same ceil resize/letterbox; source decode LRU only',panel_pairs=selected,storage=storage()))
        task(2,'DONE','Tensor/label/source roundtrip PASS; mmap cache; all190 source parents preserved')
    print('TENSOR QA COMPLETE',flush=True)

if __name__=='__main__':build()
