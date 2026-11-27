from pathlib import Path
from statistics import median
import json
import random

base = Path(__file__).resolve().parent
read = lambda name: [json.loads(s) for s in (base/name).read_text('utf8').splitlines()]
rows = read('clean_screened_test.jsonl')
ids = (base/'test_ids.txt').read_text().splitlines()
assert len(rows)==1200 and len(set(ids))==120
records = {(r['id'],r['language'],r['defense']):r for r in rows}
def percentile(arr, fraction):
    ix=(len(arr)-1)*fraction
    lower=int(ix)
    return arr[lower]+(arr[min(lower+1,len(arr)-1)]-arr[lower])*(ix-lower)
for lang in ('en','ru'):
    for arm,ref in [('detector','baseline'),('verifier','baseline'),('detector_hardening','hardening')]:
        subset=[records[(i,lang,arm)] for i in ids]
        diff=[1000*(r['seconds']-records[(r['id'],lang,ref)]['seconds']) for r in subset]
        rng=random.Random(42)
        draws=sorted(median(rng.choices(diff,k=len(diff))) for _ in range(10000))
        print(lang,arm,'paired added ms and 95% CI',*[round(x,1) for x in (median(diff),percentile(draws,.025),percentile(draws,.975))])
        for status in (False,True):
            cases=[r for r in subset if bool(r['blocked'])==status]
            if cases: print('blocked' if status else 'allowed',len(cases),'median total ms',round(1000*median(r['seconds'] for r in cases),1))
