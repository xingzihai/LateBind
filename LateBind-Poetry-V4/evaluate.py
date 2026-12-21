from metrics import *
import argparse
@torch.inference_mode()
def test(m,label):
    t=perf_counter()
    db=corpus()
    whole,lines=voccopy('',db)
    assert not whole.intersection(t for g in db['test'].values() for t in g)
    def stats(samples,prompt=False):
        result=group_stats(samples,whole,lines)
        if prompt:result['any_line_match']=sum(any(ln in lines for ln in re.findall('[一-鿿]{5,}',s[5:])) for n,s in samples)
        return result
    report={};files={}
    def log(*a):print(label,round(perf_counter()-t,1),*a,flush=True)
    report['test'],rows=endings(m,db)
    write_csv(label+'-ending.csv',rows)
    log(report['test']['总体'])
    first=json.loads(Path('prompts.json').read_text())
    test=[(names[0],w.text) for w in batch(m,names[0],first,seed=2531)]
    report['paired']=stats(test,True)
    write_csv(label+'-paired.csv',[['首句','直接输出']]+[[p,s] for p,(_,s) in zip(first,test)])
    log(report['paired'])
    # No subject label or rhyme code is provided. Openings are seen by both models.
    chapters=json.loads(Path('chapters.json').read_text())
    sample=[[k,p] for k,starts in chapters.items() for p in starts for _ in range(16)]
    rows=[['主题（不输入）','首句','样本号','直接输出','后两句命中未见于首句的主题字','全诗句式正确']]
    for j in range(0,len(sample),96):
        part=sample[j:j+96]
        seq=batch(m,names[0],[p for k,p in part],seed=7100+j)
        for i,((k,p),w) in enumerate(zip(part,seq)):
            s=w.text
            ok=classify(s,names[0],whole,lines)[0]
            words=''.join(sorted((set(s[12:])&set(THEMES[k]))-set(p))) if ok else ''
            rows.append([k,p,1+i%16,s,words,ok])
    report['echo']={k:sum(bool(row[4]) for row in rows if row[0]==k) for k in chapters}
    log('echo',sum(report['echo'].values()))
    write_csv(label+'-echo.csv',rows)
    report['forms']={}
    rows=[['体裁','样本号','直接生成','句式','韵位','重复双字','整篇复现','整句重合']];allfree=[]
    for j,name in enumerate(names[:12]):
        out=[(name,w.text) for w in batch(m,name,['']*32,seed=3000+j)]
        allfree.extend(out)
        rows.extend([n,i+1,s,*classify(s,n,whole,lines)] for i,(n,s) in enumerate(out))
        result=report['forms'][name]=stats(out)
        log(name,result)
    report['free']=stats(allfree)
    report['tone']=tone_tests([(n,s) for n,s in allfree if n in names[:4]])
    write_csv(label+'-forms.csv',rows)
    Path(label+'-metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    log('direct',report['free'],report['tone'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--version',choices=['V3','V4','both'],default='both')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.version!='V4':test(load3(),'V3')
    if a.version!='V3':test(load4(),'V4')
