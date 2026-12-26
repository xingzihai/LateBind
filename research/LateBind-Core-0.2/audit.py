"""Independent public audit. Pass the fixed research/V100-72h-results directory."""
from pathlib import Path
import sys, json, hashlib
import numpy as np,pandas as pd
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../public72/r')
out=Path('analysis');out.mkdir(exist_ok=True)
def table(n):return pd.read_csv(root/(n+'.csv'),float_precision='round_trip')
def read(n):return json.loads((root/(n+'.json')).read_text())
def dump(n,x):
    pd.DataFrame(x).to_csv(out/(n+'.csv'),index=False,float_format='%.12g')
manifest=(root/'SHA256SUMS').read_text().splitlines()
assert len(manifest)==25
for z in manifest:
    h,p=z.split();assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
s,a,d,h=[read(n) for n in ['experiment_summary','architecture_configs','data_statistics','heldout_nll']]
T,E,F,I,P,Q=[table(n) for n in ['training_metrics','evaluation_metrics','source_exposure','inference_benchmarks','paired_comparisons','learning']]
assert s['pass_at_1'] is None and len(P)==212 and len(I)==75
assert s['jobs']==len(T)==len(E)==150 and len(h)==132
assert a['baseline']=='d31633eb2f6f78cab8c4197323469d038463fd75'
assert not T.job.duplicated().any() and not E.job.duplicated().any()
assert set(h)==set(E[E.repo_ce.notna()].job)
assert T.groupby('mix').size().to_dict()==dict(A=60,B=60,GAP=3,REG=15,S1=6,S2=6)
expected={f'{mix}{j}-{i}-{arm}' for arm in a['params'] for i in range(3911,3917) for mix in 'AB' for j in ['J0','J1']}
assert set(T.query('mix in ["A","B"]').job)==expected
idx=['job','mix','batch','arm','seed']
assert len(T.merge(E,on=idx,validate='one_to_one'))==150
E=E.set_index('job');T=T.set_index('job')
for k in ['step','inputs','answers','real','train_s']:
    assert abs(T[k].sum()-s[k])<1e-6
X=F.groupby('job')[['nonzero','answers','logical','extra_eos','rows']].sum(min_count=1).rename(columns={'nonzero':'inputs'})
pd.testing.assert_frame_equal(X.sort_index(),T[X.columns].sort_index(),check_dtype=False,check_exact=True)
assert (F.logical+F.extra_eos-F.nonzero).dropna().eq(0).all()
assert F[F.source=='real'].logical.sum()==s['real']
assert Q.groupby('job').size().eq(4).all()
A=Q.sort_values(['job','i']).groupby('job').dev.apply(list)
assert np.allclose(np.stack(A),T.loc[A.index,['q1','q2','q3','q4']],atol=1e-14,rtol=0)
T['worse']=T.q4>T[['q1','q2','q3','q4']].min(axis=1)
assert (T.worse==T.degraded).all()
T['q4_delta']=T.q4-T[['q1','q2','q3','q4']].min(axis=1)
T['late_seen']=T.inputs-Q.groupby('job').seen.max()
T['clip_rate']=T.clipped/T.step
for k,grp in T.reset_index().groupby(['mix','batch','seed']):
    assert grp[['logical','step','inputs','answers']].nunique().max()==1
for _,row in table('train_groups').iterrows():
    sub=T[(T.mix==row.group)&(T.arm==row.arm)]
    assert len(sub)==row['count'] and sub.worse.sum()==row.worse and sub.maxMiB.max()==row.peak
    for k in ['inputs','answers','tps','answer_tps','ce','last500','q1','q2','q3','q4']:
        assert np.isclose(row[k],sub[k].mean(),rtol=0,atol=1e-6)
for _,row in table('eval_groups').iterrows():
    sub=E[(E.mix==row.group)&(E.arm==row.arm)]
    assert len(sub)==row.n
    for k in row.index[4:]:assert row[k]==sub[k].sum(),k
    if not pd.isna(row.ce):assert np.isclose(row.ce,sub.repo_ce.mean(),atol=1e-12,rtol=0)
z=d['audit'];tr=d['frozen']
for k,col in [('U','n'),('answers','y'),('functions','count')]:
    assert tr[k]==sum(z[f'train_{tag}'][col] for tag in ['csn','cp'])
assert tr['U']-3*tr['functions']==z['train']['content']
assert z['test_csn']['y']==s['heldout']['targets']
assert all(len(vals)==72 and abs(np.mean(vals)-E.loc[key,'repo_ce'])<1e-12 for key,vals in h.items())
dump('budget',T.reset_index().groupby('mix').agg(jobs=('job','size'),updates=('step','mean'),logical=('logical','mean'),eos=('extra_eos','mean'),nonzero=('inputs','mean'),answers=('answers','mean'),degraded=('worse','sum'),max_q4_gap=('late_seen','max'),mean_rise=('q4_delta','mean')).reset_index())
print(pd.read_csv(out/'budget.csv').to_string(index=False))
print('byte ratio',z['train']['byte_tokens']/z['train']['content'])
# Cluster whole paired model seeds (J0/J1 jointly) and paired repositories, conditional on this code pool.
N=30000; rng=np.random.default_rng(260219)
R=rng.multinomial(72,np.ones(72)/72,N)/72
S={n:rng.multinomial(n,np.ones(n)/n,N)/n for n in [6,3]}
def val(m,arm,sets=('J0','J1'),n=6):
    return np.array([[h[f'{m}{j}-{seed}-{arm}'] for seed in range(3911,3911+n)] for j in sets])
rows=[]
def analyze(name,ar):
    x=ar.mean(0);n=len(x)
    by_repo=x.mean(0);by_seed=x.mean(1);mean=x.mean()
    W=R@x.T
    ci=lambda vec: np.quantile(vec,[.025,.975])
    rlo,rhi=ci(W.mean(1));slo,shi=ci(S[n]@by_seed);lo,hi=ci((W*S[n]).sum(1))
    loo=lambda y:(sum(y)-y)/(len(y)-1)
    rows.append(dict(name=name,delta=mean,negative_cells=int((ar.mean(-1)<0).sum()),n_cells=ar.shape[0]*n,
         negative_repos=int((by_repo<0).sum()),positive_repos=int((by_repo>0).sum()),seed_min=by_seed.min(),seed_max=by_seed.max(),seed_n=n,
         repo_lo=rlo,repo_hi=rhi,seed_lo=slo,seed_hi=shi,cross_lo=lo,cross_hi=hi,
         loo_repo_min=loo(by_repo).min(),loo_repo_max=loo(by_repo).max(),loo_seed_min=loo(by_seed).min(),loo_seed_max=loo(by_seed).max()))
for arm in ['C0','CR','T','G','L']:
    analyze(arm+' B-A',val('B',arm)-val('A',arm))
    v=val('B',arm);analyze(arm+' J1-J0',v[1:2]-v[:1])
analyze('DID (C0-T)',val('B','C0')-val('A','C0')-val('B','T')+val('A','T'))
for p,q in [('CR','C0'),('G','T'),('C0','T'),('C0','G')]:
    analyze(p+'-'+q+' B',val('B',p)-val('B',q))
for arm in ['C0','T']:
    u=lambda mix:val(mix,arm,['J0'],3)
    analyze(arm+' S1-S2',u('S1')-u('S2'));analyze(arm+' S2-B',u('S2')-u('B'))
    v=lambda mix:T.loc[[f'{mix}J0-{i}-{arm}' for i in [3911,3912,3913]]].reset_index()
    B=v('B');H=v('S2')
    assert (B.step==H.step).all() and np.array_equal(B[['q1','q2']],H[['q1','q2']])
    print('B-S2',arm,(B.answers-H.answers).tolist(),(B.inputs-H.inputs).tolist())
dump('contrasts',rows)
print(pd.DataFrame(rows)[['name','delta','negative_cells','positive_repos','cross_lo','cross_hi','seed_min','seed_max']].round(6).to_string(index=False))
E['single']=E.dev_passed-2*E.direction; E['neither']=256-E.single-E.direction
assert (E.single>=0).all() and (E.neither>=0).all()
assert (E.new==E[['new0','new1','new2','new3']].sum(axis=1)).all()
E['single_ident_gap']=E.single-E.identical
E['altered']=256-E.identical
E['q_reset']=E['new']==0
R0=E.groupby(['mix','arm']).agg(n=('direction','size'),repo=('repo_ce','mean'),micro=('micro_ce','mean'),
    dev=('dev_passed','sum'),both=('direction','sum'),single=('single','sum'),neither=('neither','sum'),identical=('identical','sum'),
    changed=('altered','sum'),changed_all=('all','sum'),old_new=('new','sum'),old_zero=('q_reset','sum'),new0=('new0','sum'),new1=('new1','sum'),new2=('new2','sum'),new3=('new3','sum'),min_both=('direction','min'),max_both=('direction','max'),abscheck=('single_ident_gap',lambda a:a.abs().sum())).reset_index()
dump('behaviour',R0);print(R0[R0.mix.isin(['A','B'])].round(5).to_string(index=False))
records=[]
for arm in ['C0','CR','G','T','L']:
    a=E[(E.mix=='A')&(E.arm==arm)].set_index(['seed','batch'])
    b=E[(E.mix=='B')&(E.arm==arm)].set_index(['seed','batch'])
    for key,den in [('direction',256),('identical',256),('new',512),('rename',256),('all',256)]:
        diff=(b[key]-a[key])*100/den
        y=diff.groupby(level='seed').mean().to_numpy()
        records.append(dict(arm=arm,metric=key,delta_pp=diff.mean(),higher=int((diff>0).sum()),tied=int((diff==0).sum()),lower=int((diff<0).sum()),min_seed=y.min(),max_seed=y.max(),**dict(zip(['seed_lo','seed_hi'],np.quantile(S[6]@y,[.025,.975])))))
dump('behaviour_changes',records);print(pd.DataFrame(records).query("arm=='C0'").round(3).to_string(index=False))
tmp=[]
for arm in read('architecture_configs')['params']:
    z=E[(E.arm==arm)&(E.mix.isin(['A','B']))].groupby(['mix','seed']).direction.mean().unstack(0)/2.56
    z['diff']=z.B-z.A
    z['leaveout']=(z['diff'].sum()-z['diff'])/5
    tmp.append(z.reset_index().assign(arm=arm))
dump('seed_influence',pd.concat(tmp))
Y=F.merge(T[['mix','arm','seed','batch']],left_on='job',right_index=True)
Y=Y[Y.mix.isin(['A','B','S1','S2'])].copy()
Y['source_class']=np.where(Y.source.isin(['scope','real']),Y.source,'old_M')
Y=Y.groupby(['mix','job','source_class'])[['logical','nonzero','answers','rows']].sum().reset_index()
for k in ['logical','answers']:Y[k+'_ratio']=Y[k]/Y.groupby('job')[k].transform('sum')
Y=Y.groupby(['mix','source_class']).mean(numeric_only=True).reset_index()
dump('source_share',Y);print(Y.to_string(index=False))
# Keep main report estimand, mean of job throughputs; separately decompose pooled times, not equivalent.
I=I.merge(T[['arm','seed']],left_on='job',right_index=True)
assert len(I)==75 and I.groupby('job').size().eq(5).all()
m=I[I.task!='fixed'].copy()
assert ((m.task.astype(float)/m.seconds-m.requests_s).abs()<1e-10).all()
assert ((m.passed/m.seconds-m.correct_s).abs()<1e-10).all()
assert ((m.passed/(m.seconds+m.grading_s)-m.serial_correct_s).abs()<1e-10).all()
m=m[m.task=='2048'].copy();m['pre_s']=m.prefill/1000;m['rest_s']=m.seconds-m.pre_s
m['pass_ratio']=m.passed/2048;m['mean_pre_fraction']=m.pre_s/m.seconds
g=m.groupby('arm').agg(queries_s=('requests_s','mean'),good_s=('correct_s','mean'),incl_grade=('serial_correct_s','mean'),
        p95_ms=('p95','mean'),cap=('cap','sum'),peak=('peak','max'),sec=('seconds','mean'),pre=('pre_s','mean'),rest=('rest_s','mean'),
        pass_ratio=('pass_ratio','mean'),n_solved=('passed','sum'),total_s=('seconds','sum'),worst=('correct_s','min'),best=('correct_s','max'))
g['peak']/=2**20
g['pooled_good_s']=g.n_solved/g.total_s;g['pre_share']=g.pre/g.sec
g['pre_rate_needed_at_T']=g.pre/(g.n_solved/3/g.loc['T','pooled_good_s']-g.rest)
g['pre_matched_good_s']=g.n_solved/3/(g.loc['T','pre']+g.rest)
g['twice_pre_good_s']=g.n_solved/3/(g.pre/2+g.rest)
g['fixed128']=I.query("task=='fixed' and batch==128").groupby('arm').tps.mean()
g['state_KiB']=I.query("task=='fixed' and batch==128").groupby('arm').state.mean()/1024
B=T[T.mix=='B'].groupby('arm')
g['train_tps']=B.tps.mean();g['train_peak']=B.maxMiB.max();g['clip_frac']=B.clip_rate.mean()
g['train_h_160']=B.train_s.mean()/3600
g['job_h_160']=B.job_s.mean()/3600
dump('service',g.reset_index());print(g.T.round(5).to_string())
print('per-seed C0/T')
for arm in ['C0','T']:print(m[m.arm==arm][['seed','pre_s','rest_s','pass_ratio','correct_s']].round(3).to_string(index=False))
print('loss snapshots nadir',T.query('mix=="B" and worse')[['q3','q4','q4_delta']])
print('gate primary cross-check',s['pass_at_1'])
print('all integrity assertions passed')
for aa,bb in [(pd.DataFrame(s['comparisons']),P[P.seed=='mean']),(pd.DataFrame(s['groups']),table('eval_groups'))]:
    assert len(aa)==len(bb)
    if "ce" in aa:aa["ce"]=pd.to_numeric(aa["ce"])
    keys=['contrast','arm','batch','seed'] if 'contrast' in aa else ['group','arm']
    pd.testing.assert_frame_equal(aa.set_index(keys).sort_index().sort_index(axis=1),bb.set_index(keys).sort_index().sort_index(axis=1),check_dtype=False,rtol=0,atol=1e-12)
b=E[E.mix=='B']
p=b.pivot(index=['seed','batch'],values='direction',columns='arm')
dump('direction_grid',p.reset_index())
print('B direction pair wins vs C0:', (p.sub(p.C0,axis=0)>0).sum().to_dict())
print('A q4>q3',int((T[T.mix=='A'].q4>T[T.mix=='A'].q3).sum()))
print('JSON cross-check passed.')
