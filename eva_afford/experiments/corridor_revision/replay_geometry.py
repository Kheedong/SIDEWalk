"""Recompute the current-frame inputs of I, keeping archived S/D/E detections fixed."""
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from eva.geometry_3d import backproject_depth_to_xyz, fit_ground_plane_ransac
from eva.perception import PerceptionPipeline

DATASETS = ('wad_150', 'viabench_49', 'kor_120')


def capture(pipe, old, output):
    image = Image.open(old['image_path']).convert('RGB')
    w, h = image.size
    torch.cuda.synchronize()
    started = time.monotonic()
    raw_depth = pipe.predict_metric_depth(image)
    dets = pipe.detect_and_segment(image)
    roadway, sidewalk, crosswalk, exclude = [np.zeros((h, w), bool) for _ in range(4)]
    curbs = []
    for obj in dets:
        kind = obj['type']
        if obj['role'] == 'context':
            if kind == 'roadway' and obj['score'] >= .22:
                roadway |= obj['mask']
            elif kind == 'sidewalk' and obj['score'] >= .20:
                sidewalk |= obj['mask']
        elif obj['role'] == 'hazard':
            if kind not in ('crosswalk', 'curb'):
                exclude |= obj['mask']
            if kind == 'crosswalk':
                crosswalk |= obj['mask']
            elif kind == 'curb' and obj['score'] >= .22:
                curbs.append(obj['box_xyxy'])
    roadway &= ~sidewalk & ~crosswalk
    ahead = bool(np.mean(crosswalk[int(.45*h):, int(.25*w):int(.75*w)]) >= .03)
    xyz = backproject_depth_to_xyz(raw_depth)
    elev, scale, meta = fit_ground_plane_ransac(xyz, exclude_mask=exclude)
    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    temp = output.with_suffix('.tmp.npz')
    np.savez(temp, raw_depth_m=raw_depth, elev_m=elev, scale=scale,
             roadway=np.packbits(roadway), sidewalk=np.packbits(sidewalk),
             has_crosswalk=ahead, curbs=np.asarray(curbs).reshape(-1,4),
             calibration=json.dumps(meta), seconds=seconds)
    temp.replace(output)


def capture_all():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('This revision is assigned exclusively to physical GPU 3')
    t0 = time.monotonic()
    pipe = PerceptionPipeline('cuda:0')
    print('Loaded perception models', round(time.monotonic()-t0,1), flush=True)
    for ds in DATASETS:
        out = HERE/'geometry'/ds
        out.mkdir(parents=True, exist_ok=True)
        files = sorted((ROOT/'cache_v2'/ds/'scenes').glob('*.json'))
        for i, path in enumerate(files, 1):
            dest = out/path.with_suffix('.npz').name
            if not dest.exists():
                capture(pipe, json.loads(path.read_text()), dest)
            if i % 10 == 0 or i == len(files):
                print(ds, i, '/', len(files), round(time.monotonic()-t0,1), flush=True)
    (HERE/'perception_timing.json').write_text(json.dumps({
        'wall_seconds':time.monotonic()-t0,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'gpu':torch.cuda.get_device_name(0)
    }, indent=2))


def indexed_row_percentile(depth, index, q):
    """Exact percentile of archived NumPy advanced indexing, without materializing repeated rows."""
    if index.dtype == bool:
        return np.percentile(depth[index], q)
    if index.min() < 0 or index.max() > 1:
        raise ValueError('Expected 0/1 integer index in archived corridor function')
    ones = np.count_nonzero(index)
    weights = np.repeat([index.size - ones, ones], depth.shape[1])
    values = depth[:2].reshape(-1)
    order = np.argsort(values)
    cumul = np.cumsum(weights[order])
    rank = (cumul[-1] - 1) * (q / 100)
    ends = np.searchsorted(cumul, [np.floor(rank), np.ceil(rank)], side='right')
    a, b = values[order[ends]]
    return a + (b - a) * (rank - np.floor(rank))


def apply_fix(direct_all=False):
    from eva.geometry_3d import compute_safe_corridor
    legacy_path = ROOT.parent/'dataset/safeeva_v2_release/eva/geometry_3d.py'
    spec = importlib.util.spec_from_file_location('archived_geometry', legacy_path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    src = inspect.getsource(legacy.compute_safe_corridor)
    old_expr = 'np.percentile(sz[obs], 15)'
    assert src.count(old_expr) == 1
    legacy_globals = {**vars(legacy), 'indexed_row_percentile': indexed_row_percentile}
    exec(src.replace(old_expr, 'indexed_row_percentile(sz, obs, 15)'), legacy_globals)
    replay = legacy_globals['compute_safe_corridor']
    stats = []
    for ds in DATASETS:
        old_dir = ROOT/'cache_v2'/ds
        out = HERE/'cache'/ds
        (out/'scenes').mkdir(parents=True, exist_ok=True)
        if not (out/'masks').exists():
            (out/'masks').symlink_to(os.path.relpath(old_dir/'masks',out), target_is_directory=True)
        for i, orig in enumerate(sorted((old_dir/'scenes').glob('*.json'))):
            geometry_file = HERE/'geometry'/ds/orig.with_suffix('.npz').name
            while not geometry_file.exists():
                time.sleep(1)
            with np.load(geometry_file) as dense:
                raw = dense['raw_depth_m']
                n = raw.size
                kwargs = dict(depth_m=raw / float(dense['scale']), elev_m=dense['elev_m'],
                              roadway_mask=np.unpackbits(dense['roadway'],count=n).reshape(raw.shape).astype(bool),
                              sidewalk_mask=np.unpackbits(dense['sidewalk'],count=n).reshape(raw.shape).astype(bool),
                              curb_boxes_xyxy=dense['curbs'].tolist(), has_crosswalk_ahead=bool(dense['has_crosswalk']))
                new = compute_safe_corridor(**kwargs)
                original_replay = replay(**kwargs)
                scene = json.loads(orig.read_text())
                previous = scene['safe_corridor']
                # NumPy's float32 percentile interpolation can straddle the 0.01 m rounding tie.
                # Resolve any disagreement with exact archived indexing on the very same arrays.
                direct_check = direct_all or i == 0 or original_replay != previous
                if direct_check:
                    original_replay = legacy.compute_safe_corridor(**kwargs)
                stats.append(dict(dataset=ds,id=scene['id'],archived=previous,replayed=original_replay,corrected=new,
                                  direct_index_check=direct_check, ground_match=scene['ground_calibration']==json.loads(str(dense['calibration'])),
                                  capture_seconds=float(dense['seconds'])))
                scene['safe_corridor'] = new
                dest = out/'scenes'/orig.name
                if not direct_all:
                    dest.write_text(json.dumps(scene,ensure_ascii=False,indent=2))
    if direct_all:
        mismatches=[r['id'] for r in stats if r['archived']!=r['replayed']]
        (HERE/'direct_legacy_check.json').write_text(json.dumps(dict(n=len(stats), differences=mismatches),indent=2))
    else:
        (HERE/'corridor_diff.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in stats))


if __name__=='__main__':
    if sys.argv[1:] == ['capture']:
        capture_all()
    elif sys.argv[1:] == ['verify-legacy']:
        apply_fix(direct_all=True)
    elif sys.argv[1:] == ['apply']:
        apply_fix()
    else:
        raise SystemExit('Use capture, then apply.')
