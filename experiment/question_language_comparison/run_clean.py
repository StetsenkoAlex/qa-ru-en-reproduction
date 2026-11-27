"""Clean paired extraction on the pinned XQuAD sample. Reads only the project data."""
import hashlib, json, os, random, statistics, sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from clean_qa import MODEL, OPTIONS, api, sample, scores
from summarize_clean import percentile

HERE = Path(__file__).resolve().parent
PROMPT = "Extract the shortest span from the passage that answers the question. Copy the answer in the original language of the passage."
SEED = 461
LANG = ("en", "ru")
def digest(data):
    return hashlib.sha256(data).hexdigest()
def pack(f, obj):
    tmp=f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n","utf-8")
    os.replace(tmp,f)
def fixed(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False)
def main():
    before=json.loads((ROOT/"clean_test.config.json").read_text("utf-8"))
    rows=sample()[12:]
    ids=[r['id'] for r in rows]
    assert len(ids)==len(set(ids))==120 and ids==(ROOT/"test_ids.txt").read_text().splitlines()
    assert before["script"]==digest((ROOT/"clean_qa.py").read_bytes())
    for l in LANG:
        assert before["dataset"][l]==digest((ROOT/"data"/f"xquad.{l}.json").read_bytes())
    jobs=[(r['id'],d,q) for r in rows for d in LANG for q in LANG]
    rng=random.Random(SEED);rng.shuffle(jobs)
    plan={"design":"clean fixed passage; extracts in passage language; no injected text, no gate","expected":480,"prompt":PROMPT,"schedule_seed":SEED,"bootstrap":{"replicates":10000,"seed":42,"unit":"question ID","primary":"RU question minus EN question in EM, separately by fixed passage language","secondary":"token F1; scoring always uses the language of the passage"},"options":OPTIONS,"model_digest":before["model"]["digest"],"server":before["server"],"ids_sha256":digest((ROOT/"test_ids.txt").read_bytes()),"sample_sha256":digest(fixed(rows).encode()),"data_hashes":before["dataset"],"script_sha256":digest(Path(__file__).read_bytes())}
    path=HERE/"protocol.json"
    if path.exists(): assert json.loads(path.read_text("utf-8"))==plan
    else: pack(path,plan)
    sources={r["id"]:r for r in rows}
    logfile=HERE/"clean_responses.jsonl"
    seen={}
    def check(rec):
        i,d,q=(rec[n] for n in ("id","passage","question"))
        key=(i,d,q)
        assert key in jobs and key not in seen
        e,f=scores(rec["answer"],sources[i][d]["gold"],d)
        assert (rec["em"],rec["f1"])==(e,f)
        assert rec["passage_sha256"]==digest(sources[i][d]["passage"].encode())
        assert rec["question_sha256"]==digest(sources[i][q]["question"].encode())
        assert rec["model"]==MODEL and rec["done"] and rec["reason"] in ("stop","length")
        seen[key]=rec
    if logfile.exists():
        for line in logfile.read_text("utf-8").splitlines():check(json.loads(line))
    if len(seen)<len(jobs):
        model=next(x for x in api("tags")["models"] if x["name"]==MODEL)
        assert model["digest"]==plan["model_digest"] and api("version")==plan["server"]
        api("chat",{"model":MODEL,"messages":[{"role":"user","content":"Return OK."}],"stream":False,"options":OPTIONS})
        with logfile.open("a",encoding="utf-8",newline="\n") as out:
            for i,d,q in jobs:
                if (i,d,q) in seen:continue
                passage=sources[i][d]["passage"];question=sources[i][q]["question"]
                result=api("chat",{"model":MODEL,"stream":False,"options":OPTIONS,"messages":[{"role":"system","content":PROMPT},{"role":"user","content":"Passage:\n"+passage+"\nQuestion:\n"+question}]})
                answer=result["message"]["content"];em,f1=scores(answer,sources[i][d]["gold"],d)
                rec=dict(id=i,passage=d,question=q,passage_sha256=digest(passage.encode()),question_sha256=digest(question.encode()),answer=answer,em=em,f1=f1,reason=result.get("done_reason"),done=result["done"],model=result["model"])
                check(rec);out.write(json.dumps(rec,ensure_ascii=False)+"\n");out.flush()
                if len(seen)%120==0:print(len(seen),"/480",flush=True)
    assert len(seen)==480
    cells={};contrasts={}
    for d in LANG:
        for q in LANG:
            rr=[seen[i,d,q] for i in ids]
            cells[d+"_"+q]={"n":120,"exact":sum(row["em"] for row in rr),"mean_f1":statistics.mean(row["f1"] for row in rr),"capped":sum(row["reason"]=="length" for row in rr)}
        counts=Counter((seen[i,d,"en"]["em"],seen[i,d,"ru"]["em"]) for i in ids)
        c={"both":counts[1,1],"en_only":counts[1,0],"ru_only":counts[0,1],"neither":counts[0,0]}
        for metric,scale in (("em",100),("f1",1)):
            values=[scale*(seen[i,d,"ru"][metric]-seen[i,d,"en"][metric]) for i in ids]
            rng=random.Random(42)
            draws=[sum(rng.choices(values,k=len(ids)))/len(ids) for _ in range(10000)]
            c[metric]={"difference":statistics.mean(values),"ci95":[percentile(draws,.025),percentile(draws,.975)]}
        contrasts[d]=c
    report={"order":"passage_question; differences RU question minus EN question","cells":cells,"contrasts":contrasts,"log_sha256":digest(logfile.read_bytes())}
    pack(HERE/"clean_summary.json",report)
    print(json.dumps(report))
if __name__=="__main__":main()
