"""Generate technical review images from frozen source annotations and predictions."""
import csv
from PIL import Image,ImageDraw
from .common import *
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.recall_recovery import read_bgr


def main():
    out=REPORT/'qa';out.mkdir(exist_ok=True)
    with (REPORT/'label_review.csv').open(encoding='utf-8') as f:review=list(csv.DictReader(f))
    coco=read_json(DATA/'coco/train.json');ims={i['id']:i for i in coco['images']};gts=gt_by_image(coco)
    for page in range(2):
        sheet=Image.new('RGB',(1200,1700),'white')
        for j,row in enumerate(review[page*15:page*15+15]):
            iid=int(row['image_id']);im=ims[iid];img=Image.fromarray(read_bgr(DATA/im['file_name'])[:,:,::-1]);img.thumbnail((390,300));d=ImageDraw.Draw(img)
            for g in gts[iid]:
                b=g['box'];d.rectangle([b[0]*img.width/im['width'],b[1]*img.height/im['height'],b[2]*img.width/im['width'],b[3]*img.height/im['height']],outline='lime',width=1)
            x=(j%3)*400;y=(j//3)*340;sheet.paste(img,(x,y+25));ImageDraw.Draw(sheet).text((x+5,y+5),f'Train {iid}; {row["GT"]} GT; {row["selection"][:8]}',fill='black')
        sheet.save(out/f'train_review_{page+1}.jpg')
    coco=read_json(DATA/'coco/val.json');ims={i['id']:i for i in coco['images']};gts=gt_by_image(coco)
    for profile in ['I0','I3']:
        recs={r['image_id']:r for r in read_jsonl(REPORT/f'profiles/{profile}/predictions.jsonl')};th=read_json(REPORT/f'profiles/{profile}/metrics.json')['point']['thresholds']
        sheet=Image.new('RGB',(1500,650),'white')
        # Fixed same-val crops compare dense nearby targets without selecting aesthetically favorable outputs.
        for j,iid in enumerate([129,85,155,86,186]):
            im=ims[iid];image=Image.fromarray(read_bgr(DATA/im['file_name'])[:,:,::-1]);image.thumbnail((300,600));d=ImageDraw.Draw(image)
            sx,sy=image.width/im['width'],image.height/im['height']
            for g in gts[iid]:
                b=g['box'];d.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='lime',width=1)
            for p in recs[iid]['predictions']:
                if p['detector_score']>=th[p['class_id']]:
                    b=p['bbox_xyxy'];d.rectangle([b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy],outline='red',width=1)
            sheet.paste(image,(j*300,30));ImageDraw.Draw(sheet).text((j*300+4,5),f'{profile} val{iid}: GT green/pred red',fill='black')
        sheet.save(out/f'{profile}_smoke.jpg')


if __name__=='__main__':main()
