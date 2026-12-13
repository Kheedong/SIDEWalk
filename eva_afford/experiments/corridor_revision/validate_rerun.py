"""Check the finished run matrix, scene IDs and reuse provenance before publication."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT/'outputs_v2'
OUT = HERE/'outputs'
SUFFIXES = {'wad_150':'wad150','viabench_49':'viabench49','kor_120':'kor120_en'}
FAMILIES = ('qwen25vl7b','internvl35_8b','llava_ov_7b')
VARIANTS = ('no_step_fields','no_corridor_slot','coarse_cues','nearest_hazards','no_path_gate')


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def expected_files():
    expected = set()
    for fp in ARCHIVE.glob('*.jsonl'):
        row = json.loads(fp.open().readline())
        if fp.name.startswith(FAMILIES) and row['mode'] in ('M3_full','M3_text','M1_depth'):
            expected.add(fp.name)
    for ds,tag in SUFFIXES.items():
        expected.update(f'qwen25vl7b_{variant}_{tag}.jsonl' for variant in VARIANTS)
        for family in FAMILIES:
            name=f'{family}_m_naive_{tag}.jsonl'
            if not (ARCHIVE/name).exists():
                expected.add(name)
    return expected


def main():
    expected=expected_files()
    actual={f.name for f in OUT.glob('*.jsonl')}
    assert expected==actual,(expected-actual,actual-expected)
    report={}
    generation_rows={family:read_rows(HERE/f'{family}_generations.jsonl') for family in FAMILIES}
    generated={family:{r['key']:r for r in rows} for family,rows in generation_rows.items()}
    assert all(len(rows)==len(generated[family]) for family,rows in generation_rows.items())
    accounted={family:set() for family in FAMILIES}
    for name in sorted(expected):
        family=next(f for f in FAMILIES if name.startswith(f))
        ds=next(ds for ds,tag in SUFFIXES.items() if tag.split('_')[0] in name)
        rowset=read_rows(OUT/name)
        sceneids={p.stem for p in (ROOT/'cache_v2'/ds/'scenes').glob('*.json')}
        assert len(rowset)==len(sceneids)==len({r['id'] for r in rowset})
        assert {r['id'] for r in rowset}==sceneids
        gen=generated[family]
        bases={}
        tally=Counter()
        for r in rowset:
            rev=r['revision']
            src=rev['source']
            key=rev['input_sha256']
            expected_key=(r['model']+'\0'+rev['image_sha256']+'\0'+rev['prompt_sha256']+'\0greedy80').encode()
            assert key==hashlib.sha256(expected_key).hexdigest()
            if src in ('historical_same_input','corrected_full_same_input'):
                source_path=(ARCHIVE if src=='historical_same_input' else OUT)/rev['source_file']
                if source_path not in bases:
                    bases[source_path]={q['id']:q for q in read_rows(source_path)}
                parent=bases[source_path][r['id']]
                if src=='corrected_full_same_input':
                    assert key==parent['revision']['input_sha256']
            else:
                parent=gen[key]
                accounted[family].add(key)
            assert r['prediction']==parent['prediction'] and r['raw_prediction']==parent['raw_prediction']
            if r['mode']=='M_naive':
                assert r['safe_corridor'] is None and r['abstention_guardrail'] is None and r['dyn_lambda']==0
            if r['mode']=='no_corridor_slot':
                assert r['safe_corridor'] is None
            tally[src]+=1
        report[name]={'n':len(rowset),'sources':dict(tally)}
    diff=read_rows(HERE/'corridor_diff.jsonl')
    assert len(diff)==319 and len({r['id'] for r in diff})==319
    repeat=[r for fam in FAMILIES for r in read_rows(HERE/f'{fam}_repeat_controls.jsonl')]
    assert len(repeat)==9
    assert all(accounted[family]==set(generated[family]) for family in FAMILIES)
    assert len({(family, row['dataset']) for family in FAMILIES
                for row in read_rows(HERE/f'{family}_repeat_controls.jsonl')})==9
    direct=json.loads((HERE/'direct_legacy_check.json').read_text())
    assert direct=={'n':319,'differences':[]}
    all_sources=Counter()
    for condition in report.values():
        all_sources.update(condition['sources'])
    summary=dict(conditions=len(report),predictions=sum(r['n'] for r in report.values()),
                 same_input_controls=len(repeat),same_input_matches=sum(r['match'] for r in repeat),
                 fresh_generations_by_family={f:len(generated[f]) for f in FAMILIES},
                 fresh_generations_excluding_controls=sum(map(len,generated.values())),
                 row_sources=dict(all_sources),
                 replay_agreement=sum(r['archived']==r['replayed'] for r in diff),
                 direct_legacy_matches=direct['n'],
                 condition_checks=report)
    (HERE/'run_validation.json').write_text(json.dumps(summary,indent=2))
    stats=read_rows(HERE/'generation_runs.jsonl')
    assert {r['file'] for r in stats}==expected and len(stats)==len(expected)
    start=int(subprocess.check_output(['stat','-c','%W',str(HERE/'perception.log')], text=True))
    end=max(p.stat().st_mtime for p in OUT.glob('*.jsonl'))
    def utc(stamp):
        return datetime.fromtimestamp(stamp,tz=timezone.utc).isoformat(timespec='seconds')
    resources={
        'card':'physical GPU 3 only',
        'start_utc_perception_log_created':utc(start),
        'end_utc_last_matrix_file_finalized':utc(end),
        'wall_seconds_including_overlap_and_recovery':round(end-start,1),
        'perception':json.loads((HERE/'perception_timing.json').read_text()),
        'torch_process_peaks_bytes':{
            f:{k:max(r[k] for r in stats if r['file'].startswith(f)) for k in ['gpu_peak_allocated','gpu_peak_reserved']}
            for f in FAMILIES
        },
        'recovery_utc': '2026-12-11T06:49:03Z',
        'last_durable_prediction_before_recovery_utc':'2026-12-11T06:48:31Z',
    }
    samples_path=HERE/'gpu_samples_after_recovery.csv'
    if samples_path.exists():
        samples=[line.split(',') for line in samples_path.read_text().splitlines() if line.strip()]
        resources['sampled_after_recovery']={
            'interval_seconds':10,'samples':len(samples),'max_device_used_mib':max(int(s[4]) for s in samples),
            'min_device_free_mib':min(int(s[5]) for s in samples),
        }
    (HERE/'run_resources.json').write_text(json.dumps(resources,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='condition_checks'}))


if __name__=='__main__':
    main()
