"""Exploratory developer-set summaries. No model access or program execution."""
from analyze38 import *

def measure(root,dest):
    split=read(P(__file__).resolve().parent/'splits38.json')['dev']
    stats=split['stats']
    targets=stats['input_tokens']+split['rows']-stats['prompt_tokens']
    records=[]
    changes=[]
    for folder in sorted((root/'probes').iterdir()):
        path=folder/'scored'
        def free(mode):return rows(path/f'dev-{mode}.jsonl')
        ref=free('normal')
        traces=rows(folder/'dev-forced.jsonl')
        assert ref==free('clone')==rows(root/'outputs'/folder.name/'scored/dev-normal.jsonl')
        assert len(ref)==512
        for i,x in enumerate(traces):
            assert x['id']==ref[i]['id'] and x['normal']==x['clone']
            assert x['id'].endswith(f'-{i//2%4}-{i%2}')
        for mode in ('normal','clone','off','swap','reverse'):
            outputs=free(mode)
            gold=[x[mode] for x in traces]
            assert [x['id'] for x in ref]==[x['id'] for x in outputs]
            # First divergent token, conditional on one of the two reference choices.
            bits=mean(math.log1p(math.exp(-x['margin'])) for x in gold)/math.log(2)
            dev_ce=read(root/'jobs'/folder.name/'summary.json')['trajectory'][-1]['dev_ce']
            records.append(dict(job=folder.name,mode=mode,n=len(ref),targets=targets,
                choice_bits=bits,normal_total_bits=dev_ce*targets/len(ref)/math.log(2),
                free=sum(x['ok'] for x in outputs),
                paired=sum(x['ok'] and y['ok'] for x,y in zip(outputs[::2],outputs[1::2])),
                syntax=sum(x['reason']=='syntax' for x in outputs),
                cap=sum(not x['eos'] for x in outputs),
                prefix_equal=sum(x['tokens'][:i['index']]==y['tokens'][:i['index']] for x,y,i in zip(ref,outputs,traces)),
                prefix_equal_when_lost=sum(x['ok'] and not y['ok'] and x['tokens'][:i['index']]==y['tokens'][:i['index']]
                                           for x,y,i in zip(ref,outputs,traces)),
                lost=sum(x['ok'] and not y['ok'] for x,y in zip(ref,outputs)),
                forced=sum(x['ok'] for x in gold),forced_both=sum(x['ok'] and y['ok'] for x,y in zip(gold[::2],gold[1::2])),
                forced_opposite=sum(x['top']==traces[j^1]['target'] for j,x in enumerate(gold)),
                mean_margin=mean(x['margin'] for x in gold),median_abs_margin=median(abs(x['margin']) for x in gold)))
        for mask,edit in ((1,'direction'),(2,'names'),(4,'wording_and_comparator')):
            pairs=[(x,traces[j^mask]) for j,x in enumerate(traces) if not j&mask]
            assert all((x['target']==y['target'])==(mask!=1) for x,y in pairs)
            changes.append(dict(job=folder.name,edit=edit,n=len(pairs),
                top_changed=sum(x['normal']['top']!=y['normal']['top'] for x,y in pairs),
                both_forced=sum(x['normal']['ok'] and y['normal']['ok'] for x,y in pairs),
                first_dot_diff=mean(abs(x['key_query'][0]-y['key_query'][0]) for x,y in pairs),
                second_dot_diff=mean(abs(x['key_query'][1]-y['key_query'][1]) for x,y in pairs),
                abs_margin_diff=mean(abs(x['normal']['margin']-(-1 if mask==1 else 1)*y['normal']['margin']) for x,y in pairs)))
    table(dest/'memory.csv',records)
    table(dest/'alignment.csv',changes)

if __name__=='__main__':measure(*map(P,sys.argv[1:]))
