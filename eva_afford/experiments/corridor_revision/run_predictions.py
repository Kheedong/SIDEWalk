"""Paired reruns on GPU 3. Reuse only exact single-image, single-prompt inputs."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from rouge_score import rouge_scorer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from run_v2_vlm import UnifiedVLMEngine, load_cached_scene
from eva.pairing import select_top_k_scene
from eva.prompt_builder import build_vlm_prompt, clean_prediction_text, use_visual_som
from eva.som_renderer import render_som_overlay

OUTPUT = HERE/'outputs'
QWEN = 'Qwen/Qwen2.5-VL-7B-Instruct'
DATASETS = {'wad_150':'wad150','viabench_49':'viabench49','kor_120':'kor120_en'}
PREDICTION_KEYS = ('raw_prediction','prediction','latency_ms','word_count','rouge')
SCORER = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bitstream(image_path, paired, masks, dst, som):
    if som:
        render_som_overlay(str(image_path), paired, masks_by_det_index=masks,out_path=dst)
        return dst, digest(dst.read_bytes())
    return image_path, digest(image_path.read_bytes())


def old_files(family):
    matches = []
    for p in sorted((ROOT/'outputs_v2').glob(f'{family}*.jsonl')):
        row = json.loads(p.open().readline())
        if row['mode'] in ('M3_full','M3_text','M1_depth'):
            matches.append(p)
    # Static full is the reference for every new intervention.
    def priority(path):
        name=path.name
        main=('k2_lam10_steps_wad150' in name or 'k2_lam05_steps_viabench49' in name
              or 'k2_lam0_steps_kor120_en' in name)
        reference='m3_full_k2_lam0_steps' in name and not name.endswith('_ko.jsonl')
        return (not main and not reference,not main,name)
    return sorted(matches,key=priority)


class Rerun:
    def __init__(self, family):
        self.family = family
        self.journal = HERE/f'{family}_generations.jsonl'
        self.generated = {r['key']:r for r in records(self.journal)} if self.journal.exists() else {}
        self.engine = None
        self.controls = HERE/f'{family}_repeat_controls.jsonl'
        self.controlled = {r['dataset'] for r in records(self.controls)} if self.controls.exists() else set()
        self.work = HERE/'working'
        self.work.mkdir(exist_ok=True)
        self.image_temp = self.work/f'{family}.jpg'
        self.reference_rows = {}
        OUTPUT.mkdir(exist_ok=True)

    def generate(self, model, image, prompt, reference, key, file, scene_id, control=False):
        if self.engine is None:
            # Multiple processes share the single authorized card. Reserve loading headroom
            # and serialize model initialization so two workers cannot claim the same free VRAM.
            required = 21 * 1024**3
            while self.engine is None:
                with (HERE/'working'/'load.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    free, _ = torch.cuda.mem_get_info(0)
                    if free >= required:
                        self.engine = UnifiedVLMEngine(model)
                        torch.cuda.synchronize()
                    else:
                        print('Waiting for 21 GiB free on GPU 3; free GiB:',round(free / 1024**3,2),flush=True)
                if self.engine is None:
                    time.sleep(10)
        raw, elapsed = self.engine.generate(str(image),prompt,max_new_tokens=80)
        pred = clean_prediction_text(raw)
        score = None
        if reference:
            score = {k:round(s.fmeasure,4) for k,s in SCORER.score(reference,clean_prediction_text(pred)).items()}
        result = dict(key=key, raw_prediction=raw,prediction=pred,word_count=len(pred.split()),
                      latency_ms=round(elapsed,1),rouge=score,file=file,id=scene_id)
        if not control:
            append(self.journal,result)
            self.generated[key]=result
        return result

    def run(self, path, dataset, variant=None):
        name = path.name if variant is None else f'{self.family}_{variant}_{DATASETS[dataset]}.jsonl'
        dest = OUTPUT/name
        archive = records(path)
        archive_ids = [r['id'] for r in archive]
        assert len(set(archive_ids))==len(archive_ids)
        independent = variant in ('m_naive','no_corridor_slot')
        cache = (ROOT/'cache_v2'/dataset) if independent else (HERE/'cache'/dataset)
        assert set(archive_ids)=={p.stem for p in (cache/'scenes').glob('*.json')}
        if dest.exists():
            result = records(dest)
            if [r['id'] for r in result] != archive_ids:
                raise ValueError(f'Missing/misordered IDs in {dest}')
            if variant is None and 'm3_full_k2_lam0_steps' in name and not name.endswith('_ko.jsonl'):
                self.reference_rows[dataset]={r['id']:r for r in result}
            print('Complete', name,flush=True)
            return
        t0 = time.monotonic()
        out = []
        for i,base in enumerate(archive):
            sid=base['id']
            if variant is not None:
                base=dict(base,top_k='2',dyn_lambda=0.0,dist_unit='steps',lang='en')
            scene,masks=load_cached_scene(cache,sid)
            paired=select_top_k_scene(scene,base['top_k'],base['dyn_lambda'])
            mode=base['mode']; native=(variant is None)
            if native:
                prompt=build_vlm_prompt(mode,scene,paired,lang=base['lang'],dist_unit=base['dist_unit'])
                old_scene=dict(scene,safe_corridor=base['safe_corridor'])
                old_paired=dict(paired,safe_corridor=base['safe_corridor'])
                old_prompt=build_vlm_prompt(mode,old_scene,old_paired,lang=base['lang'],dist_unit=base['dist_unit'])
                som=use_visual_som(mode)
            elif variant == 'm_naive':
                mode='M_naive'
                prompt=build_vlm_prompt(mode,scene,paired)
                som=False
            else:
                from interventions import prepare
                paired,prompt,masks=prepare(variant,scene,masks,dataset)
                mode=variant
                som=True
            image,img_hash=bitstream(Path(base['image_path']),paired,masks,self.image_temp,som)
            prompt_hash=digest(prompt.encode())
            model=base['model']
            key=digest((model+'\0'+img_hash+'\0'+prompt_hash+'\0greedy80').encode())
            info=dict(input_sha256=key,prompt_sha256=prompt_hash,image_sha256=img_hash)
            same_ref=self.reference_rows.get(dataset,{}).get(sid,{})
            row=dict(base,mode=mode,safe_corridor=None if independent else scene['safe_corridor'],
                     abstention_guardrail=None if variant=='m_naive' else paired.get('abstention_guardrail'),revision=info)
            # Selected objects/masks and original image are frozen for the two I fixes.
            if native and old_prompt==prompt:
                source='historical_same_input'
                prediction=base
                info['source_file']=path.name
                if 'm3_full_k2' in path.name and dataset not in self.controlled:
                    check=self.generate(model,image,prompt,base['reference_alter'],key,name,sid,control=True)
                    append(self.controls,dict(file=name,id=sid,dataset=dataset,input_sha256=key,old=base['prediction'],
                                              repeated=check['prediction'],match=base['prediction']==check['prediction']))
                    self.controlled.add(dataset)
            elif not native and same_ref.get('revision',{}).get('input_sha256')==key:
                source='corrected_full_same_input'
                prediction=same_ref
                info['source_file']=path.name
            elif key in self.generated:
                source='reused_fresh_generation'
                prediction=self.generated[key]
                info['source_file']=prediction['file']
            else:
                source='corrected_inference' if native else 'new_inference'
                prediction=self.generate(model,image,prompt,base['reference_alter'],key,name,sid)
                info['source_file']=name
            for k in PREDICTION_KEYS: row[k]=prediction[k]
            info['source']=source
            out.append(row)
            if (i+1)%25==0:
                print(name,i+1,'/',len(archive),round(time.monotonic()-t0,1),flush=True)
        tmp=dest.with_suffix('.partial')
        tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
        tmp.replace(dest)
        if native and 'm3_full_k2_lam0_steps' in name and not name.endswith('_ko.jsonl'):
            self.reference_rows[dataset]={r['id']:r for r in out}
        append(HERE/'generation_runs.jsonl',dict(file=name,n=len(out),seconds=time.monotonic()-t0,
               sources={k:sum(r['revision']['source']==k for r in out) for k in sorted({r['revision']['source'] for r in out})},
               gpu_peak_allocated=torch.cuda.max_memory_allocated(),gpu_peak_reserved=torch.cuda.max_memory_reserved()))
        print('Saved',dest,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=('qwen25vl7b','internvl35_8b','llava_ov_7b'))
    parser.add_argument('--variants',action='store_true')
    parser.add_argument('--independent',action='store_true')
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='3' or torch.cuda.device_count()!=1:
        raise RuntimeError('This revision is assigned exclusively to physical GPU 3.')
    run=Rerun(args.family)
    if args.independent:
        for ds,tag in DATASETS.items():
            archive=ROOT/'outputs_v2'
            # A full-run record supplies common source-scene metadata for the new jobs.
            refs=[p for p in old_files(args.family) if tag in p.name and 'm3_full_k2' in p.name and 'meters' not in p.name]
            ref=min(refs, key=lambda p: ('lam0_steps' not in p.name,p.name))
            if not (archive/f'{args.family}_m_naive_{tag}.jsonl').exists():
                run.run(ref,ds,'m_naive')
            if args.family=='qwen25vl7b':
                run.run(ref,ds,'no_corridor_slot')
        return
    for p in old_files(args.family):
        dataset=next(k for k,v in DATASETS.items() if v.split('_')[0] in p.stem)
        run.run(p,dataset)
    if args.variants:
        if args.family!='qwen25vl7b': raise ValueError('The intervention matrix uses Qwen.')
        from interventions import VARIANTS
        for ds,tag in DATASETS.items():
            reference=ROOT/'outputs_v2'/f'qwen25vl7b_m3_full_k2_lam0_steps_{tag}.jsonl'
            modes = (('m_naive',) if ds=='viabench_49' else ()) + tuple(VARIANTS)
            for variant in modes:
                run.run(reference,ds,variant)


if __name__=='__main__':
    main()
