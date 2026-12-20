"""Deterministic train/val geometry sheets, mirror deltas and dedup candidates."""
import csv
from PIL import Image, ImageDraw, ImageOps
from ..common import ROOT, DATA, REPORT, LABELS, read_json, read_jsonl, write_json

OUT=REPORT/'label_qa'


def crop_panel(row, ann, title, size=(300,320)):
    x1,y1,x2,y2=ann['bbox_xyxy']
    side=max(x2-x1,y2-y1)*2.5
    cx,cy=(x1+x2)/2,(y1+y2)/2
    crop=(max(0,int(cx-side/2)),max(0,int(cy-side/2)),min(row['width'],int(cx+side/2)+1),min(row['height'],int(cy+side/2)+1))
    with Image.open(ROOT/row['source_path']) as im:
        im=im.crop(crop).convert('RGB')
    d=ImageDraw.Draw(im)
    points=[(p[0]-crop[0],p[1]-crop[1]) for p in ann['source_geometry']['points']]
    d.line(points+[points[0]], fill='#00ffff',width=max(1,int(side/200)))
    d.rectangle((x1-crop[0],y1-crop[1],x2-crop[0],y2-crop[1]),outline='#ff3030',width=max(1,int(side/130)))
    panel=Image.new('RGB',size,'#181818')
    im=ImageOps.contain(im,(size[0],size[1]-45))
    panel.paste(im,((size[0]-im.width)//2,40))
    d=ImageDraw.Draw(panel)
    d.text((5,4),title,fill='white')
    d.text((5,20),f"ID {row['image_id']} / ann {ann['annotation_id']} / {row['split']}",fill='white')
    return panel


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_jsonl(DATA/'manifest.jsonl')
    lookup={r['image_id']:r for r in rows}
    selections={}
    # Five regions per class: tiny, large, median, sparse image, dense image; train/val only.
    for k,name in enumerate(LABELS):
        pool=[(r,a) for r in rows if r['split'] in ('train','val') for a in r['annotations'] if a['class_id']==k]
        area=lambda item:(item[1]['bbox_xyxy'][2]-item[1]['bbox_xyxy'][0])*(item[1]['bbox_xyxy'][3]-item[1]['bbox_xyxy'][1])
        byarea=sorted(pool,key=area)
        candidates=[byarea[0],byarea[-1],byarea[len(byarea)//2],min(pool,key=lambda x:len(x[0]['annotations'])),max(pool,key=lambda x:len(x[0]['annotations']))]
        selected=[]
        for pair in candidates+byarea:
            if pair[1]['annotation_id'] not in [a['annotation_id'] for _,a in selected]:
                selected.append(pair)
            if len(selected)==5:break
        sheet=Image.new('RGB',(1500,320),'black')
        for i,(r,a) in enumerate(selected):
            sheet.paste(crop_panel(r,a,name),(300*i,0))
        sheet.save(OUT/f'{k}_{name}.jpg',quality=94)
        selections[name]=[dict(image_id=r['image_id'],annotation_id=a['annotation_id']) for r,a in selected]
    audit=read_json(REPORT/'data_audit.json')
    for i,pair in enumerate(audit['near_duplicate_candidates']):
        sheet=Image.new('RGB',(800,580),'#181818')
        for j,key in enumerate(['source_a','source_b']):
            r=lookup[int(pair[key])]
            with Image.open(ROOT/r['source_path']) as im:
                thumb=ImageOps.contain(im.convert('RGB'),(395,535))
            sheet.paste(thumb,(400*j,40))
            ImageDraw.Draw(sheet).text((400*j+5,8),f"ID {r['image_id']} {r['split']} group={r['group_id']}",fill='white')
        sheet.save(OUT/f'dedup_{i}.jpg',quality=93)
    issues=list(csv.DictReader((REPORT/'annotation_issues.csv').open(encoding='utf-8')))
    panels=[]
    for issue in issues:
        r=lookup[int(issue['source_id'])]
        a=next(a for a in r['annotations'] if a['annotation_id']==int(issue['annotation_id']))
        panels.append(crop_panel(r,a,issue['kind']))
    for start in range(0,len(panels),5):
        sheet=Image.new('RGB',(1500,320),'black')
        for j,panel in enumerate(panels[start:start+5]):sheet.paste(panel,(j*300,0))
        sheet.save(OUT/f'technical_{start//5}.jpg',quality=94)
    write_json(OUT/'index.json',dict(classes=selections,near_duplicate_candidates=audit['near_duplicate_candidates'],
                                   technical_issues=issues,legend='red=bbox; cyan=author polygon; label correctness not clinically verified'))
    print('QA sheets:',OUT)


if __name__=='__main__':main()
