"""Validate the static publication using only the Python 3.10+ standard library."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
def check(ok,reason):
    if not ok:
        raise ValueError(reason)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def same(a,b):
    return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8)
def main():
    hashes=(ROOT/'SHA256SUMS').read_text('utf8').splitlines()
    seen=set()
    for entry in hashes:
        value,name=entry.split('  ',1)
        p=ROOT/name
        check(name not in seen and p.resolve().is_relative_to(ROOT) and not p.is_symlink(),name)
        check(p.is_file() and digest(p)==value,name)
        seen.add(name)
    check({'README.md','bootstrap.ps1','start_mcp.py','tools/engine.sha256','tools/checkpoint.sha256','tools/verify.py','data/summary.csv','data/benchmarks.json','data/utterances.csv','data/quality.json'}<=seen,'incomplete manifest')
    core=(ROOT/'tools/engine.sha256').read_text('utf8').splitlines()
    check(len(core)==17,'core files')
    for item in core:
        value,name=item.split('  ',1)
        check(name in seen and name.startswith('study/engine_v2/') and digest(ROOT/name)==value,name)
    check(digest(ROOT/'tools/checkpoint.sha256')=='99708499be6e365150b8356129b862b3f2f0299d78e242d0b32c87d36ca61226','external model manifest')
    check(digest(ROOT/'results/pilot-hot.json')=='105030c32a06cf7021c2451bc2b6050fcee72281de7de5805651298cfc3f0f3c','expert order')
    print('ENGINE_OK 17 frozen core files, checkpoint manifest and expert order')
    data=json.loads((ROOT/'data/benchmarks.json').read_text('utf8'))
    check(data['schema']=='drama3.m2.public.1' and data['sample_rate_hz']==44100,'schema')
    check(digest(ROOT/'data/summary.csv')==data['source_summary_sha256'],'original CSV')
    with (ROOT/'data/summary.csv').open(encoding='utf-8-sig',newline='') as f:
        summary={row['profile']:row for row in csv.DictReader(f)}
    with (ROOT/'data/utterances.csv').open(encoding='utf-8-sig',newline='') as f:
        timing=list(csv.DictReader(f))
    check(len(timing)==198 and len(data['utterance_ids'])==18,'utterance count')
    profiles=data['profiles']
    check(set(profiles)==set(summary) and len(profiles)==20,'profiles')
    for key,v in profiles.items():
        row=summary[key]
        check(v['status']==row['status'] and int(row['rounds'])==v['rounds'],key)
        if row['status']=='JOB_LIMIT':
            check(v['held_s'] is None and not row['wait_mean_s'] and all(9 in t for t in v['events']),key)
            continue
        check(same(v['held_s'],float(row['wait_mean_s'])) and same(v['rtf'],float(row['pooled_rtf'])),key)
        check(same(v['local_gib'],float(row['dxgi_local_gib'])) and same(v['commit_gib'],float(row['process_commit_gib'])),key)
        check(same(v['held_s'],sum(v['waits'])/len(v['waits'])) and same(v['rtf'],v['held_s']/v['audio_s']),key)
    for k,values in data['utterances'].items():
        rows=[r for r in timing if r['profile']==k]
        check([r['utterance'] for r in rows]==data['utterance_ids'],k)
        for row,(a,b,n) in zip(rows,values,strict=True):
            check([float(row['round_1_ms']),float(row['round_2_ms']),int(row['samples_per_round'])]==[a,b,n],k)
            check(same(float(row['mean_wait_s']),(a+b)/2000) and same(float(row['audio_s']),n/44100),k)
        for i in [0,1]:
            check(same(sum(r[i] for r in values)/1000,profiles[k]['waits'][i]),k)
        check(same(sum(r[2] for r in values)/44100,profiles[k]['audio_s']),k)
    for t in ('24','16','12','8'):
        choice=data['tiers'][t]
        x=profiles[choice['engine']]
        b=profiles[choice['base']]
        check(x['local_gib']<=int(t) and x['job_gib']<=x['job_limit_gib'] and x['status']=='PASS',t)
        if t in ('24','16'):
            check(b['status']=='PASS' and b['job_limit_gib']==x['job_limit_gib'] and x['codes']==x['pcm']==b['codes']==b['pcm']==36,t)
            check(same(b['audio_s'],x['audio_s']) and same(b['held_s']/x['held_s'],choice['speed']),t)
            print(t,'GiB',f"{choice['speed']:.2f}x")
        else:
            check(choice['speed'] is None and b['status']=='JOB_LIMIT' and b['job_limit_gib']==20,t)
            print(t,'GiB','baseline hit process limit, ratio omitted')
    check(len(data['pairs'])==10 and sum(r['pcm_samples'] for r in data['pairs'])==26255360,'paired counts')
    check(profiles['e8']['precision']=='lossy_w8g128_approved_blind','precision')
    q=json.loads((ROOT/'data/quality.json').read_text('utf8'))
    check(q['schema']=='drama3.quality.public.1' and q['source_m2_sha256']==data['source_sha256'],'quality schema')
    score=q['scored']
    check(score['sentences']*score['draws']==score['held_out']+score['edited']+score['s2c']==score['w8_eos']==100,'W8 count')
    check(score['v1']==score['v2']=='SCREENED' and score['v1_holds']==score['v2_holds']==0 and sum(score['v1_advisory_count'].values())==48,'screens')
    vote=q['listening']
    check(vote['listeners']==1 and vote['pairs']==vote['w8_preferred']+vote['ties']+vote['control_preferred']==6,'listening')
    ctrl=q['control']
    check(ctrl['id']=='S1C' and not ctrl['scored'] and not vote['s1c_included'],'control scope')
    check(len(ctrl['rows'])==len({r['seed'] for r in ctrl['rows']})==5 and all(r['fp8']['finish']=='eos' for r in ctrl['rows']),'control rows')
    caps=[r for r in ctrl['rows'] if r['w8']['finish']=='length']
    check([r['seed'] for r in caps]==[2200,10103] and all(r['w8']['frames']==ctrl['max_frames']==192 for r in caps),'W8 control')
    check([r['w8']['trailing_s'] for r in caps]==[6.46,6.11],'tail lengths')
    print('QUALITY_OK 100 scored, 48 screen-one advisories, 6 listening pairs, 2/5 separate W8 control caps')
    print('PUBLIC_DATA_OK',len(hashes),'files',len(timing),'paired timing rows')
    print('Source evidence SHA-256',data['source_sha256'])
    print('Validates the published files and arithmetic only. Raw audio and model weights are excluded.')
if __name__=='__main__':
    main()
