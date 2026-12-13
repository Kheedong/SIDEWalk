"""Trace final mentions to the slot exposure of the fixed input interventions."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_v2_all import (
    ASC_PAT, DESC_PAT, HANDRAIL_PAT, STAIR_POS_PAT, TACTILE_PAT,
    has_positive_mention, infer_gt_stair_polarity,
)

DATASETS = {'wad_150':'wad150','viabench_49':'viabench49','kor_120':'kor120_en'}
VARIANTS = ('no_step_fields','no_corridor_slot','coarse_cues','nearest_hazards','no_path_gate')
PATTERNS = {'tactile_paving':TACTILE_PAT, 'handrail':HANDRAIL_PAT}
STAIR_SOURCES = {
    'wad_150': ROOT/'data/wad_hazard_150.jsonl',
    'viabench_49': ROOT/'data/viabench_subset/viabench_eval.jsonl',
}


def read_rows(path):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    by_id = {r['id']:r for r in rows}
    assert len(rows) == len(by_id)
    return by_id


def save_csv(name, rows):
    with (HERE/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stated_direction(text):
    up = has_positive_mention(text, ASC_PAT)
    down = has_positive_mention(text, DESC_PAT)
    if up and down:
        return 'both'
    if up or down:
        return 'ascending' if up else 'descending'
    return 'unstated'


def stair_direction_rows(dataset, inputs, full, no_step):
    rows = []
    for sid, ref in read_rows(STAIR_SOURCES[dataset]).items():
        is_stair = 'stairs' in ref['hazard_tags'] or has_positive_mention(
            ref['alter'], STAIR_POS_PAT, remove_paces=True)
        direction = infer_gt_stair_polarity(ref)
        if not (is_stair and direction):
            continue
        scene = json.loads((HERE/'cache'/dataset/'scenes'/f'{sid}.json').read_text())
        candidates = [o for o in scene['objects'] if o['type'] == 'stairs']
        selected = [o for o in candidates if o['det_index'] in inputs[sid]['full_hazards']]
        selected_polarities = [o['stair_info']['polarity'] for o in selected]
        full_direction = stated_direction(full[sid]['prediction'])
        no_step_direction = stated_direction(no_step[sid]['prediction'])
        rows.append(dict(dataset=dataset, id=sid, truth=direction, detected=int(bool(candidates)),
                         any_correct_candidate=int(any(o['stair_info']['polarity']==direction for o in candidates)),
                         selected_directions='|'.join(selected_polarities),
                         full_direction=full_direction, no_step_direction=no_step_direction,
                         full_correct=int(direction==full_direction), no_step_correct=int(direction==no_step_direction)))
    return rows


def main():
    evidence = read_rows(HERE/'intervention_evidence.jsonl')
    exposures = []
    changes = []
    stair_rows = []
    for ds, suffix in DATASETS.items():
        inputs = {sid:r for sid,r in evidence.items() if r['dataset']==ds}
        counts = Counter()
        names = ('m3_full_k2_lam0_steps',) + VARIANTS
        for name in names:
            outputs = read_rows(HERE/'outputs'/f'qwen25vl7b_{name}_{suffix}.jsonl')
            assert outputs.keys() == inputs.keys()
            if name == names[0]:
                full = outputs
            else:
                same_hash = sum(out['revision']['input_sha256']==full[sid]['revision']['input_sha256']
                                for sid,out in outputs.items())
                text_changed = sum(out['prediction']!=full[sid]['prediction'] for sid,out in outputs.items())
                reused = sum(out['revision']['source'] not in ('new_inference', 'corrected_inference')
                             for out in outputs.values())
                changes.append(dict(dataset=ds,variant=name,n=len(outputs),identical_full_input=same_hash,
                                    reused_output=reused,different_text=text_changed))
            if ds in STAIR_SOURCES and name == 'no_step_fields':
                stair_rows.extend(stair_direction_rows(ds, inputs, full, outputs))
            if name not in (names[0], 'coarse_cues'):
                continue
            mode = 'coarse' if name=='coarse_cues' else 'full'
            for sid, out in outputs.items():
                row = inputs[sid]
                offered = {o['type'] for o in row[mode+'_cues']}
                for kind, positive in row['cue_labels'].items():
                    key = (mode,kind,positive,kind in offered)
                    counts[key,'n'] += 1
                    counts[key,'mentions'] += bool(has_positive_mention(out['prediction'],PATTERNS[kind]))
        for mode in ('full','coarse'):
            for kind in next(iter(inputs.values()))['cue_labels']:
                for positive in (True, False):
                    for offered in (True, False):
                        k = (mode,kind,positive,offered)
                        exposures.append(dict(dataset=ds,variant=mode,cue=kind,annotated=int(positive),
                                              slot=int(offered),frames=counts[k,'n'],mentions=counts[k,'mentions']))
    save_csv('cue_slot_to_output.csv', exposures)
    save_csv('intervention_output_changes.csv', changes)
    save_csv('stair_slot_to_output.csv', stair_rows)


if __name__ == '__main__':
    main()
