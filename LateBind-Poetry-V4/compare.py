"""Summarize raw, matched predictions. Bootstrap work-level differences for interpretation."""
import numpy as np, csv,json
from pathlib import Path
def read(v,k):
    return list(csv.reader(open(v+'-'+k+'.csv',encoding='utf-8-sig')))[1:]
def pct(n,k):return f'{n}/{k}（{n/k:.1%}）'
ver=['V3','V4']
r=[json.loads(Path(v+'-metrics.json').read_text()) for v in ver]
rng=np.random.default_rng(80918)
def ci(d):
    x=np.asarray(d)
    boot=rng.choice(x,(4000,len(x))).mean(1)*100
    a,b=np.quantile(boot,[.025,.975])
    return f'{x.mean()*100:+.1f} [{a:+.1f}, {b:+.1f}]'
def relative(k,judge,stride=1):
    a,b=[read(v,k) for v in ver]
    d=np.asarray([int(judge(y))-int(judge(x)) for x,y in zip(a,b)])
    return ci(d.reshape(-1,stride).mean(1))
a,b=r
rows=[['评测项目',*ver,'变化及 95% 区间（百分点）']]
def table(title,func,interval=''):
    rows.append([title]+[func(x) for x in r]+[interval])
def events(title,k,judge,stride=1):
    vals=[]
    for v in ver:
        data=read(v,k)
        vals.append(pct(sum(judge(x) for x in data),len(data)))
    rows.append([title,*vals,relative(k,judge,stride)])
def score(x):return x['test']['总体']
table('测试集汉字交叉熵 ↓',lambda x:'%.3f'%score(x)['char_loss'])
table('下一字命中率',lambda x:f"{score(x)['hit']:.2%}")
table('收尾非句末字交叉熵 ↓',lambda x:'%.3f'%score(x)['tail_loss'])
events('末段更匹配原前文','ending',lambda y:float(y[7])<float(y[8]))
events('仅换首句时更认可原作结尾','first',lambda y:float(y[3])<float(y[4]))
events('偏好原作的承转顺序','order',lambda y:float(y[3])<float(y[4]))
events('后半出现新主题字','echo',lambda y:bool(y[4]),16)
for title,k in [('五言续写句式','form_ok'),('五言续写同韵异字','rhyme_ok'),('五言续写出现重复双字 ↓','dup_pair')]:
    table(title,lambda x:pct(x['paired'][k],128))
events('五言同韵异字，额外 8 组种子','rhyme',lambda y:int(y[4]),8)
for title,index in [('直接生成句式',3),('直接生成韵位',4),('直接生成有重复双字 ↓',5),('整篇复现训练作品 ↓',6),('出现训练集完整小句 ↓',7)]:
    events(title,'forms',lambda row:int(row[index]))
for title,q in [('诗句偶数位交替','within'),('诗句间偶数位粘对','between')]:
    table(title,lambda x:pct(x['tone'][q+'_ok'],x['tone'][q+'_n']))
    table('　可判字对覆盖率',lambda x:pct(x['tone'][q+'_n'],x['tone'][q+'_all']))
def md(x):
    return ['| '+' | '.join(y)+' |' for y in [x[0],['---']+['---:']*(len(x[0])-1),*x[1:]]]
log=list(csv.DictReader(open('log.csv')))
best=min(log[1:],key=lambda row:float(row['char_loss']))
report=['# LateBind-Poetry V4 与 V3 同题实测','',
 '每版各 7,137,920 个参数。主训练 '+log[-1]['step']+' 步，日志内有效用时 '+log[-1]['seconds']+' 秒，累计 '+f"{int(log[-1]['tokens']):,}"+' 个正例字符位置。按验证集汉字交叉熵选中第 '+best['step']+' 步。前 600 步使用 6 条线程，之后恢复训练使用 2 条线程。时长不含预训练、验证包测试和未保留的尝试。','',
 '## 主结果','',
 '两版均关闭额外辅助，固定体裁、位置提示、温度 0.8 和前 32 个候选字，逐位置共用随机数。未按分数择优。空白处未估区间。','',*md(rows),'',
 '区间由 4,000 次配对重抽样给出。主题测试和八组押韵复测以首句分组，其余按作品或样本对重抽。跨零意味着这批样本不足以确定变化方向。抽样区间不涵盖训练随机性、作者聚类或用字表误差。','',
 '## 分体裁','',
 '每类从空白开始写 32 对，只输入体裁。韵位检查要求句式也正确，具体检查不等于完整格律鉴定。留出集逐字预测按原作真实前文计算。','']
f=[['体裁','留出篇数','V3 命中率','V4 命中率','V3 句式','V4 句式','V3 韵位','V4 韵位']]
for name in a['forms']:
    f.append([name,str(a['test'][name]['n'])]+[f"{x['test'][name]['hit']:.2%}" for x in r]+[str(x['forms'][name][key]) for key in ['form_ok','rhyme_ok'] for x in r])
fresh=list(csv.reader(open('new-prompts.csv',encoding='utf-8-sig')))[1:]
diff=np.asarray([int(y[4])-int(y[3]) for y in fresh])
raw=json.loads(Path('before/V4-metrics.json').read_text())
rawextra=list(csv.reader(open('before/V4-rhyme.csv',encoding='utf-8-sig')))[1:]
report+=md(f)+['','## 韵脚校准与追加题','',
'首轮生成后发现五言押韵率下降。保留 V3 声律权重，另用训练集拟合了诗体偶句末字的两个软分数。下表保留校准前后结果。前 3 行复用了同一组测试题，最后一行首次将这些七言首句用于续写，校准完成后才抽样。','',
*md([['任务','V3','V4 校准前','V4 校准后'],
['固定首句 128 次',pct(a['paired']['rhyme_ok'],128),pct(raw['paired']['rhyme_ok'],128),pct(b['paired']['rhyme_ok'],128)],
['额外 8 组种子',pct(sum(int(y[4]) for y in read('V3','rhyme')),1024),pct(sum(int(y[4]) for y in rawextra),1024),pct(sum(int(y[4]) for y in read('V4','rhyme')),1024)],
['十二体裁',pct(a['free']['rhyme_ok'],384),pct(raw['free']['rhyme_ok'],384),pct(b['free']['rhyme_ok'],384)],
['七言新题',pct(sum(int(y[3]) for y in fresh),len(fresh)),'未测',pct(sum(int(y[4]) for y in fresh),len(fresh))]]),'',
'七言新题从七言四句留出集提取，排除出现于训练集完整句表的首句。底层留出作品仍与逐字评测共用。押韵差异及 95% 配对重抽样区间为 '+ci(diff)+' 个百分点。','',
'## 只给首句时的主题延续','',
'每个主题 3 个首句，每句续写 16 次。未向模型传入主题名。统计末两句出现至少一个新主题字的作品数，排除给定首句已有的字。V4 的构思监督与此指标共用主题字表，词表命中不能判断情感、语义和意境是否连贯。','']
report+=md([['主题','V3 / 48','V4 / 48']]+[[k,str(a['echo'][k]),str(b['echo'][k])] for k in a['echo']])
def chosen(v):
    if v=='no-plan':return read(v,'first')
    allrows=read(v,'first')
    return [row for k in list(a['forms'])[:4] for row in [r for r in allrows if r[0]==k][:96]]
assert [q[:3] for q in chosen('V4')]==[q[:3] for q in chosen('no-plan')]
def echo(v):
    return [bool(x[4]) for x in read(v,'echo')]
def opening(v):
    return [float(x[3])<float(x[4]) for x in chosen(v)]
def ablation(v):
    return [v if v!='no-plan' else 'V4 关闭构思',pct(sum(opening(v)),384),pct(sum(echo(v)),480)]
t=[['版本','仅替换首句，原收尾胜出','末两句出现新的主题字']]+[ablation(v) for v in ['V3','no-plan','V4']]
report+=['','## 关闭构思的对照','',
'关闭 V4 的构思向量注入与意象加分，保留全部其他权重及 V3 的上下文和音韵通道。首句替换仅在四种诗体的前 96 篇各做一次，共 384 篇。主题延续使用相同的 480 道生成题。','',*md(t),'',
'相对关闭构思的 V4，开启后的配对变化及 95% 重抽样区间如下，单位为百分点。','',
'- 首句替换 '+ci(np.asarray(opening('V4'),int)-np.asarray(opening('no-plan'),int)),
'- 主题字延续 '+ci((np.asarray(echo('V4'),int)-np.asarray(echo('no-plan'),int)).reshape(-1,16).mean(1)),
'','这项消融实验只能解释现有权重在推理时对构思模块的依赖，未另训一个相同预算的无构思版本。']
report+=['','## 读数边界','',
'- 末段测试把同一个结尾分别接在原作和同体裁的其他作品之后。换序测试则对调中间两句或两联。打分都不计标点和每句最后一字，声调、句式和局部搭配仍可能影响分数。另有一项只换掉第一小句，保留中间与末段。三者都不直接等于创作审美。','- 韵脚由训练后的字音向量打分，韵位由句谱给出。声调和部分押韵监督来自与评测相同的韵表，未做独立韵书验证。两版共用 V3 声律权重。V4 最后额外拟合了偶句末字分数，复测及新题详见上表。平仄测试只比较偶数位置的关系，多音或不明的字对会排除。','- 重复双字包括词牌规定的叠句。整句命中指至少五个汉字的完整小句。未命中不能证明原创。天净沙和山坡羊的训练样本只有 35 和 38 首，测试各 4 首，暂不宜泛化。','']
Path('对比.md').write_text('\n'.join(report))
print('\n'.join(md(rows)))
