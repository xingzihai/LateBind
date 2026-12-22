from analyze37 import *
def combine(file,keys,metrics,fn):
    totals=defaultdict(Counter)
    for r in csv.DictReader(open(file)):
        if fn(r):
            totals[tuple(r[k] for k in keys)].update({k:int(r[k] or 0) for k in metrics.split()})
    return [dict(zip(keys,key),**v) for key,v in sorted(totals.items())]
if __name__=='__main__':
    sc=combine('scope.csv',['arm','suite'],'n ok source transformed pairs both eight positive_margin first_top prefer_correct class_correct both_signals_but_fail',lambda r:r['phase'] in ('mix','O'))
    table('overall.csv',sc)
    panels=combine('panels.csv',['arm','panel'],'n ok pairs both eight positive_margin first_top prefer_correct class_correct',lambda r:True)
    table('by_panel.csv',panels)
    failures=combine('diagnosis.csv',['arm','panel'],'n ok wrong prefer_correct_wrong margin_correct_wrong version_only both_wrong three_wrong before at after pref_version_only',lambda r:True)
    table('by_error.csv',failures)
    for x in sc:
        if x['suite']=='confirm':
            for metric in ['n','ok','both','eight','pairs','class_correct']:
                assert x[metric]==sum(r[metric] for r in panels if r['arm']==x['arm']),(x,metric)
    for f in failures:
        assert f['wrong']+f['ok']==f['n'] and f['before']+f['at']+f['after']==f['prefer_correct_wrong']
