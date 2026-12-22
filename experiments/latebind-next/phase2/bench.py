"""Serial reference microbenchmarks, full-history span models only. Fresh worker per cell."""
import time,resource,json,subprocess,sys,tracemalloc,gc
from shortcuts import OUT,REPORT,write,read
from inference import prepare_inputs,Recurrent,ExtraCell,load,complete,Marginal,propose,np,greedy
from segmentation import prepare

def bench(mode,n):
    w,c=load(OUT/f'mix-{mode}-span-11.npz'),prepare('char')
    letter='上海在浙江和江苏之间。春天来了，花开了。'
    text=(letter*n)[:n]
    q='上海在哪里？'
    ids,lens,lengths=prepare_inputs(c,[(text,q)])
    Cell=Recurrent if mode in ('post','read') else ExtraCell
    def prefill():
        cell=Cell(w,mode,1)
        h=cell.ingest(ids,lens)
        keys,pay=complete(ids,lengths,h,4)
        z=h[:,-1].copy()
        return cell,z,keys,pay
    cells=[]
    for repeat in range(10):
        t=time.perf_counter_ns()
        cell,z,keys,pay=prefill()
        mid=time.perf_counter_ns()
        dist=Marginal(1)
        for _ in range(8):
            g,p,_=propose(w,z,keys,pay,'span')
            tok,_=dist.advance(g,p,pay)
            z=cell.ingest(tok[:,None])[:,0]
        end=time.perf_counter_ns()
        if repeat: cells.append([(mid-t)/1e6,(end-mid)/8e6])
        del cell,z,keys,pay,dist
    gc.collect()
    tracemalloc.start()
    cell,z,keys,pay=prefill()
    live,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    state=(cell.state.nbytes if mode in ('read','post') else sum(a.nbytes for bank in cell.banks for a in bank))
    meta=cell.lens.nbytes+cell.valid.nbytes if mode=='attention' else 0
    rows=list(read(OUT/'dev.jsonl'))[:96]
    duration=[]
    hits=0
    for r in rows:
        start=time.perf_counter_ns()
        ids,lens,lengths=prepare_inputs(c,[(r['text'],r['q'])])
        obj,out,k,p=prefill()
        pred=greedy(w,obj,out,k,p,'span')[0][0]
        hits+=int(c.decode(pred,False)==r['a'])
        duration.append((time.perf_counter_ns()-start)/1e9)
    pre,step=np.median(cells,axis=0)
    return dict(mode=mode,context=n,source_utf8_bytes=len(text.encode()),positions=n+5+len(c.encode(q)),
        address_fp32_bytes=keys.nbytes,content_int32_bytes=pay.nbytes,query_bytes=z.nbytes,
        core_bytes=state,core_meta_bytes=meta,weight_bytes=sum(x.nbytes for x in w.values()),
        prefill_live_traced=live,prefill_peak_traced=peak,prefill_transient_traced=peak-live,
        peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        prefill_ms=pre,incremental_ms=step,dev96=dict(hits=hits,median_ms=1000*np.median(duration),
            p95_ms=1000*np.percentile(duration,95),requests_s=len(rows)/sum(duration),correct_s=hits/sum(duration)))

if __name__=='__main__':
    if len(sys.argv)>1: print(json.dumps(bench(sys.argv[1],int(sys.argv[2]))))
    else:
        results=[]
        for n in [32,128,384]:
            for mode in ['read','post','multi','attention']:
                rec=json.loads(subprocess.check_output([sys.executable,__file__,mode,str(n)]))
                results.append(rec)
                print(mode,n,round(rec['prefill_ms'],3),round(rec['incremental_ms'],3),flush=True)
        write(REPORT/'bench.json',results)
