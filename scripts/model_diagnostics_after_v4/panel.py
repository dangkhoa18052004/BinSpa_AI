"""CPU-only tensor-view prediction overlays for the predeclared visual panel."""
import torch
from PIL import Image,ImageDraw
from ultralytics import YOLO
from .common import *
from scripts.skin_multicondition_v4.data import dataset
def main():
 torch.set_num_threads(4);cfg=read_json(CD/'protocol.json');cases=read_json(RD/'visual_panel_manifest.json')['cases'];ds=dataset(True);out=RD/'visual_panel';models={n:YOLO(m['weights']).model.float().eval() for n,m in cfg['models'].items()};trace=[]
 with session('cpu','visual_predictions') as deadline:
  for n,model in models.items():model.model[-1].end2end=True;model.set_head_attr(max_det=2000)
  for c in cases:
   item=ds.sample(c['pool_index'],c['augmentation_seed']);pixels=item['img'].permute(1,2,0).numpy();j=c['index'];row={'index':j,'parent_id':c['parent_id']}
   for name,model in models.items():
    with torch.no_grad():pred=model(item['img'][None].float()/255)[0][0]
    pred=pred[pred[:,4]>=.001];pred=pred[torch.argsort(pred[:,4],descending=True,stable=True)][:500];pic=Image.fromarray(pixels.copy());draw=ImageDraw.Draw(pic);keep=0
    for p in pred:
     if float(p[4])>=cfg['models'][name]['thresholds'][int(p[5])]:
      box=p[:4].clamp(0,1280).tolist()
      if box[2]>=box[0] and box[3]>=box[1]:draw.rectangle(box,outline='lime' if name=='B0' else 'orange',width=2);keep+=1
    pic.resize((640,640)).save(out/f'{j:02}_{name}.jpg');row[name]=dict(raw=len(pred),kept=keep)
   trace.append(row);assert time.monotonic()<deadline
  for page in range(4):
   sheet=Image.new('RGB',(1800,1200),'#222222');draw=ImageDraw.Draw(sheet)
   for offset in range(6):
    j=page*6+offset
    for col,kind in enumerate(['tensor_GT','B0','R0']):
     im=Image.open(out/f'{j:02}_{kind}.jpg');im.thumbnail((300,360));x=(offset%2)*900+col*300;y=(offset//2)*400;sheet.paste(im,(x,y));draw.text((x,y+365),f'{j:02} {kind}',fill='white')
   sheet.save(out/f'predictions_{page}.jpg')
  write_json(RD/'visual_prediction_trace.json',dict(device='CPU float32',view='same augmented tensor, single pass; technical overlay, not deployment metrics',cases=trace,thresholds_fixed=True))
 print('PANEL COMPLETE',flush=True)
if __name__=='__main__':main()
