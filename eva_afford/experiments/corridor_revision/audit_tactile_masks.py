"""Check whether KOR outdoor tactile slots intersect their scene's original CVAT polygons."""
import csv
import json
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from eva.pairing import select_top_k_scene
from interventions import prepare

DATA = ROOT.parent/'dataset/korean_pedestrian_dataset'
EXAMPLE_FILES = {
    'kor189_MP_SEL_SUR_000400':'tactile_overlap_check.png',
    'kor189_MP_SEL_SUR_005395':'tactile_zero_overlap.png',
}


@lru_cache(maxsize=None)
def image_annotations(xml_path):
    return {image.attrib['name']: image for image in ET.parse(xml_path).getroot().findall('image')}


def ground_truth(meta, image_shape):
    name = Path(meta['image_path']).name
    ann = image_annotations(DATA/meta['label_path'])[name]
    height, width = image_shape
    # CVAT records these vertices in original image pixels. Refuse mismatched shapes.
    if (int(ann.attrib['height']),int(ann.attrib['width'])) != (height,width):
        raise ValueError(f"CVAT and inference image dimensions differ for {name}")
    mask = np.zeros((height,width),np.uint8)
    for polygon in ann.findall('polygon'):
        if polygon.attrib['label'] != 'braille_guide_blocks':
            continue
        points = np.array([[float(v) for v in pair.split(',')] for pair in polygon.attrib['points'].split(';')])
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask.astype(bool)


def draw_panel(rgb, labels, selected, title):
    panel = rgb.copy()
    for region, color, size in [(labels,(0,174,249),6),(selected,(241,65,76),3)]:
        edges, _ = cv2.findContours(region.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel,edges,-1,color,size,cv2.LINE_AA)
    panel = cv2.resize(panel,(640,360),interpolation=cv2.INTER_AREA)
    panel = cv2.copyMakeBorder(panel,44,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
    cv2.putText(panel,title,(8,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(35,35,35),1,cv2.LINE_AA)
    return panel


def main():
    manifest = [json.loads(l) for l in (ROOT/'data/kor_eval_120.jsonl').read_text().splitlines()]
    metadata = {r['id']:r for r in map(json.loads,(DATA/'metadata_index.jsonl').read_text().splitlines())}
    result = []
    for row in manifest:
        if row['subset']!='outdoor_sidewalk_surface':
            continue
        sid = row['id']
        scene = json.loads((HERE/'cache/kor_120/scenes'/f'{sid}.json').read_text())
        gt = ground_truth(metadata[sid], (scene['height'],scene['width']))
        assert gt.any() == row['has_braille_gt'], sid
        full = select_top_k_scene(scene,2,0)
        coarse,_,masks = prepare('coarse_cues', scene, {}, 'kor_120')
        panels = []
        for name, pair in [('full',full),('coarse',coarse)]:
            selected = np.zeros_like(gt)
            for cue in pair['selected_affordances']:
                if cue['type'] != 'tactile_paving':
                    continue
                i = cue['det_index']
                if name == 'coarse':
                    selected |= masks[i]
                else:
                    with np.load(HERE/'cache/kor_120/masks'/f'{sid}.npz') as data:
                        selected |= data[f'det_{i}'].astype(bool)
            overlap = int(np.sum(gt & selected)); pred = int(selected.sum())
            result.append(dict(id=sid,input=name,gt_pixels=int(gt.sum()),slot_pixels=pred,
                               intersection=overlap,overlap_fraction=overlap/pred if pred else None))
            if sid in EXAMPLE_FILES:
                with Image.open(scene['image_path']) as src:
                    rgb = np.array(src.convert('RGB'))
                panels.append(draw_panel(rgb, gt, selected, f"{name.title()}     Blue: GT      Red: tactile slot"))
        if panels:
            Image.fromarray(np.hstack(panels)).save(HERE/EXAMPLE_FILES[sid])
    assert len(result)==210
    with (HERE/'tactile_mask_overlap.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    for name in ('full','coarse'):
        rows=[r for r in result if r['input']==name and r['gt_pixels'] and r['slot_pixels']]
        fractions=np.array([r['overlap_fraction'] for r in rows])
        print(name,'offered on positive',len(rows),'any intersection',sum(fractions>0),'fraction quartiles',
              np.quantile(fractions,[0,.25,.5,.75,1]).tolist(),'zero overlap',[r['id'] for r in rows if not r['intersection']])

if __name__=='__main__':
    main()
