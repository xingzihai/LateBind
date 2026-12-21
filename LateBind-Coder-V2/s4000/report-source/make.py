import html,sys,os,math,statistics as st,json,zipfile,collections,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
obs=Path('../audit/observed')
raw=zipfile.ZipFile('../results.zip')
load=lambda p:json.loads(raw.read(p+'.json'))
lines=lambda s:[json.loads(a) for a in s.splitlines()]
sources=lambda n:lines(raw.read('evaluation/'+n+'.jsonl'))
jj=lambda n:json.loads((obs/(n+'.json')).read_text())
d=jj('statistics');speed=d['speed'];val=load('validation');loss=d['source'];gpu=load('evaluation/speed')
su=jj('supplement'); cpu=jj('length')['series']
l,t=sources('late'),sources('transformer')
q=lines(Path('../audit/suite.jsonl').read_text());a=lines((obs/'predictions.jsonl').read_text())
tasks={x['id']:(x,y) for x,y in zip(q,a)}
E=html.escape
L='#007c73';T='#6146bb';ink='#162838';muted='#536a79'
names=['late','transformer']
F='<span class="a">LateBind</span>';G='<span class="b">Transformer</span>'
leg='<div class="legend"><span class="key">LateBind</span><span class="key t">Transformer</span></div>'
mark='<svg viewBox="0 0 34 24"><path d="M1,20 L12,4 H20 L9,20Z" fill="#007c73"/><path d="M14,20 L25,4 H33 L22,20Z" fill="#6146bb"/></svg>'
parts=[]
def page(k,label,cn,content):
    parts.append(f'''<section id="p{k}" class="page {'end' if k==10 else ''}">
    <header><span class="brand">{mark} LateBind <span style="color:#718695">/</span> Coder V2</span><span class="tag">{k:02} &nbsp; {label}</span></header>
    <div class="body">{content}</div>
    <footer><span>{cn}　·　MTT S4000　/　7.14M × 2</span><span>2026.12.21　　 {k:02} / 10</span></footer></section>''')
def title(h,p):return f'<h2>{h}</h2><div class="lead">{p}</div>'
def sec(h):return f'<h3>{h}</h3>'
def row(h):return f'<div class="row"><h3>{h}</h3>{leg}</div>'
def note(s):return f'<div class="note">{s}</div>'
def box(h,p,kind=''):return f'<div class="box {kind}"><b>{h}</b>{p}</div>'
def grid(a,b):return f'<div class="grid"><div>{a}</div><div>{b}</div></div>'
def panel(h,p):return f'<div class="panel"><h4>{h}</h4>{p}</div>'
def kpis(rows):return '<div class="kpis">'+''.join(f'<div class="kpi"><b>{a}</b><strong>{b}</strong><span>{c}</span></div>' for a,b,c in rows)+'</div>'
def table(c,rows,style='',em=()):
    s=f'<div class="scroll"><table class="{style}"><thead><tr>'+''.join(f'<th>{a}</th>' for a in c)+'</tr></thead><tbody>'
    for j,r in enumerate(rows):
        s+=f'<tr class="{"em" if j in em else ""}">'+''.join(f'<td>{a}</td>' for a in r)+'</tr>'
    return s+'</tbody></table></div>'
def code(h,x,alt=False):
    return f'<div class="snip {"alt" if alt else ""}"><h4 class="{"b" if alt else "a"}">{h}</h4><pre>{E(x)}</pre></div>'
def pair(u,v,ha='LateBind',hb='Transformer'):return grid(code(ha,u),code(hb,v,True))
def item(n,h,p):return f'<div class="lineitem"><strong>{n:02}</strong><div><b>{h}</b><p>{p}</p></div></div>'
def svg(width,height,els):return f'<svg xmlns="http://www.w3.org/2000/svg" class="plot" viewBox="0 0 {width} {height}">'+els+'</svg>'
def text(x,y,s,color=muted,a='start',size=12,bold=0):return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{a}">{s}</text>'
def line(x,y,x2,y2,col='#d9e4e8',w=1):return f'<path d="M{x},{y} L{x2},{y2}" stroke="{col}" fill="none" stroke-width="{w}"/>'
def rect(x,y,w,h,col):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{col}"/>'
def bars(rr,top=100,fmt=lambda v:f'{v:.1f}%',slot=44,x0=130,W=695,pad=77):
    h=slot*len(rr)+6
    v=''
    for j,(label,u,vv) in enumerate(rr):
        y=j*slot+slot/2+3
        v+=text(0,y+4,label,ink,'start',12.5,1)
        for dy,val,col in [(-12,u,L),(3,vv,T)]:
            w=(W-pad-x0)*val/top
            v+=rect(x0,y+dy,W-pad-x0,9,'#eef3f5')+rect(x0,y+dy,w,9,col)+text(W-1,y+dy+9,fmt(val),col,'end',12.4,1)
    return '<div class="graphscroll">'+svg(W,h,v)+'</div>'
def plot(ds,width,height,low,high,dev=False):
    x0=52 if dev else 39;x1=width-13;y0=12;y1=height-26
    n=len(ds)
    x=lambda j:x0+(x1-x0)*j/(n-1)
    y=lambda v:y1-(y1-y0)*(max(low,min(high,math.log10(max(v,1e-8))))-low)/(high-low)
    v=''
    for m in range(low,high+1):
        if not dev and m%2:continue
        yy=y(10**m)
        lab=(f'{10**m:.4f}'.rstrip('0').rstrip('.') if m<0 else str(10**m)) if dev else f'1e{m}'
        v+=line(x0,yy,x1,yy)+text(x0-6,yy+4,lab,muted,'end',11.2)
    for j in (range(n) if dev else [0,49,99]):
        v+=text(x(j),height-5,str((j+1)*(10 if dev else 1))+'%',muted,'middle',10.8)
    for i,col in enumerate((L,T)):
        dpath=' '.join(('M' if j==0 else 'L')+str(round(x(j),2))+','+str(round(y(ds[j][i]),2)) for j in range(n))
        v+=f'<path d="{dpath}" stroke="{col}" stroke-width="{2.4 if dev else 1.35}" fill="none" stroke-linejoin="round" {"stroke-dasharray=\"5 3\"" if i==1 else ""}/>'
        if dev:
            for j in range(n):
                v+=f'<circle cx="{x(j)}" cy="{y(ds[j][i])}" r="3.75" fill="{col}" stroke="white" stroke-width="1"><title>{names[i]} · {(j+1)*10}% · {ds[j][i]:.7f}</title></circle>'
    return ('<div class="graphscroll">'+svg(width,height,v)+'</div>') if dev else svg(width,height,v)
def lengths(m,n,k):return [st.median(v[k] for v in cpu[m+str(n)][name]) for name in names]
def hero():
    shapes=''.join(f'<path d="M{5*i-22} 165 L{5*i+69} 76 L{5*i+59} 45 L{5*i+110} -7" fill="none" stroke="{("#53cdb8" if i<12 else "#ad9aea")}" stroke-width="1.4" opacity="{.28+i*.02}"/>' for i in range(27))
    return f'<div class="hero"><svg viewBox="0 0 245 165">{shapes}</svg><div class="tag">RESEARCH REPORT　/　PYTHON</div><h1>LateBind-Coder V2<br>双模型对照实验</h1><p>推理效率有优势，陌生代码题仍是短板。</p></div>'
page(1,'Overview','核心结论',hero()
 +kpis([('128 并发 · 解码吞吐','<span class="a" style="font-size:31px;color:#007c73">+22.1%</span>','26,009 vs 21,296 token/s'),('同义改写 · 多通过','26 题','154 vs 128，合计 204 题'),('独立新题 · 整题通过','6 vs 7','两版各做 96 题，单次生成')])
 +row('把不同难度的任务分开看')
 +bars([('原始组合题',202/204*100,203/204*100),('原包同义改写',154/204*100,128/204*100),('第二套改写¹',155/204*100,140/204*100),('独立新题',6/96*100,7/96*100),('MBPP 子集',3/126*100,3/126*100)],slot=40)
 +note('横条表示通过全部用例的题目比例。¹ 同一批组合题换用另一套英文表述，并加入额外用例。各组有重合，不合并成总分。')
 +item(1,'值得保留的是解码架构','同一张 S4000 上，四档并发的固定长度吞吐提高 9.8% 至 22.1%。在 128 并发下，每秒完成请求数增加 18.7%，P95 延迟缩短 15.3%。')
 +item(2,'改写泛化有所改善，换题后优势消失','同一任务换一种表达，LateBind 两次都多通过了一些题。但两版在 32 道全新实用函数题上均为零通过，在 126 道外部题上也都只通过 3 道。')
 +item(3,'开发集的十几倍损失差距，被一道题放大了','复跑最终权重，LateBind 与 Transformer 的开发集通过数分别为 78 和 77。后者把“非负”写成了“正数”，这道题贡献了其约 99.6% 的损失。')
 +box('建议','继续研究 LateBind 的小缓存解码，同时把下一轮训练和选模重点放在新规则组合、数字边界及陌生函数上。暂不宣称通用 Python 能力领先。'))
def blocks(labels,classes):
    return '<div class="blocks">'+''.join(f'<div class="{k}">{v}</div>' for k,v in zip(classes,labels))+'</div>'
page(2,'Design','实验设计',title('同参数、同数据，比较两种解码器','训练记录来自用户提供的 S4000 结果包。两套最终权重在本地以严格模式加载，参数均为有限 FP32 数值。全实验只有一个训练种子，结论适用于本次实现与工作负载。')
 +table(['控制项','两版共同设置'],[
 ('参数与分词','每版 7,137,920 个参数，词表 2,444，输入与输出共享嵌入'),
 ('结构','5 层，宽度 320，5 个头，每头 64，前馈层 1,344，RoPE'),
 ('训练条件','单张 MTT S4000，FP32，PyTorch 2.11.0.post1，MUSA 2.11.0.post1'),
 ('批次与顺序','种子 2702。每步约 2,048 个填充后位置，同批次交替先后更新'),
 ('优化','AdamW，峰值学习率 0.00065，前 4% 预热，余弦衰减，梯度裁剪 1.0'),
 ('每版实际输入','26,806 步，50,000,613 个非填充 token，25,493,009 个监督目标')
 ],'left')
 +sec('差别集中在序列信息如何保存、何时读取')
 +'<div class="panel"><b class="a">LateBind</b>　<span class="note">局部窗口 64，三层门控递归，第 2 层后提取 9 个记忆槽</span>'
 +blocks(['局部注意力','递归状态','递归状态','局部注意力','递归状态'],['local','recur','recur','local','recur'])
 +'<div class="smalltxt">前两层产生的提示摘要、分隔标记和签名附近的位置，在最后一层之后由查询向量读取。生成时保留有限的窗口、递归状态与提示记忆。</div><div style="height:11px"></div><b class="b">Transformer</b>　<span class="note">每层均执行全因果注意力</span>'
 +blocks(['全注意力']*5,['']*5)
 +'<div class="smalltxt">每层保留历史键和值。解码时可直接访问更早位置，缓存随序列增长。两版的最大位置均为 2,048。</div></div>'
 +sec('5000 万 token 里有多少不同的数据？')
 +table(['来源','训练记录','采样步数','非填充 token','占比'],[[lab,f'{count:,}',f"{loss[g]['steps']:,}",f"{loss[g]['seen']:,}",f"{100*loss[g]['seen']/50000613:.1f}%"] for g,lab,count in [('oci','OpenCodeInstruct 筛选子集',12827),('mbpp','MBPP 训练子集',466),('mix','合成组合练习',50064)]],'tight')
 +note('核对训练文件共 63,357 条记录，包含相同解法的多个表述。三类题按固定节奏有放回抽样。预算包含多次复用，不能解释成 5000 万个互异的训练 token。')
 +box('时间与成本','训练循环累计 2,006.25 秒，约 33 分 26 秒，双模型配对进度为 24,922 token/s。按 2 元/小时折算约 1.11 元，未含验证、存盘、评测和空闲时间。两个模型各自计时 965.43 秒和 1,022.19 秒，其余时间用于共享步骤。'))
plots=''.join('<div><h4>'+label+'</h4>'+plot(loss[src]['curve'],218,133,-6,1)+'</div>' for src,label in [('oci','OpenCodeInstruct'),('mbpp','MBPP 训练批次'),('mix','组合练习')])
def vcode(k):return next(x['code'] for x in su[k]['dev'] if x['id']=='any5')
page(3,'Learning curves','训练与过拟合',title('损失曲线中的一次大幅波动','每版每增加约 500 万个输入 token，计算一次 78 道开发题的目标 token 平均交叉熵。完整记录补齐了此前缺失的 50% 和 60% 节点。')
 +row('训练损失按数据来源拆分')
 +f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px">{plots}</div>'
 +note('横轴为预算进度，纵轴为对数刻度。按每 50 万 token 分箱，计算箱内该来源各步损失的算术平均。实线为 LateBind，虚线为 Transformer。')
 +row('开发集平均交叉熵　·　越低越好')
 +plot([[v['late'],v['transformer']] for v in val],690,185,-4,-1,True)
 +table(['训练进度']+[str(i*10)+'%' for i in range(1,11)],[[label]+[f"{z[k]:.6f}".lstrip('0') for z in val] for k,label in zip(names,[F,G])],'tiny dev')
 +sec('最终验证损失相差 15.6 倍，实际只差一道题')
 +'<p class="smalltxt">最终权重在 CPU 上逐题重跑。LateBind 通过 78/78，Transformer 通过 77/78。后者在 1,361 个目标 token 中只有一个位置首选错误，恰好把包含零的条件写成了严格大于。输入 <code>[0]</code> 就能复现。</p>'
 +pair(vcode('late'),vcode('transformer'),'LateBind　通过','Transformer　漏掉零')
 +box('如何判断过拟合','Transformer 在 70% 后验证损失反弹，有局部退化迹象。逐题复核发现，any5 一题贡献了其最终总损失的 99.6%。LateBind 也从 90% 的最低损失小幅回升。没有全程外部集曲线，无法据此断定哪一版整体过拟合或何时最优。','warn'))
page(4,'Generalization','原始评测',title('改写题领先，外部 Python 题打平','L 代表 LateBind，T 代表 Transformer。按最终权重单次贪心生成，最多生成 128 个 token。只有通过该题全部用例才算解出。原始组合题和同义改写题共享底层任务，两者不能当作 408 道独立题。')
 +table(['原包任务',F,G,'差值 / 百分点','仅 L / 仅 T'],[
 ('组合题 · 原文','202/204  ·  99.02%','203/204  ·  99.51%','−0.49','1 / 2'),
 ('组合题 · 同义改写','154/204  ·  75.49%','128/204  ·  62.75%','+12.75','42 / 16'),
 ('MBPP 短题子集','3/126  ·  2.38%','3/126  ·  2.38%','0.00','1 / 1')],'', [1])
 +note('差值为 LateBind 减 Transformer。原包逐题配对自助法的 95% 区间依次为 [−2.45, 0.98]、[5.88, 20.10]、[−2.38, 2.38] 个百分点。模板之间相关，这些区间不包含更换训练种子的波动。')
 +sec('改写题多通过的 26 道，主要来自显式循环')
 +grid(table(['题型','题数',F,G],[(lab,n,*d['orig']['family'][g]) for g,lab,n in [('loop','循环',40),('list','列表',40),('sum','求和',40),('predicate','判断',24),('slice','切片',24),('arithmetic','算术',24),('string','字符串',12)]],'tight',[0]),'<div class="panel"><h4>优势集中在特定表述</h4><p class="smalltxt">循环题多解 19 道，列表题多解 9 道。直接求和题却少解 5 道。单看总分会遗漏这个差异。</p><h4>加测边界条件</h4><p class="smalltxt">每个组合题追加 32 个输入，共 6,528 例。要求原用例和追加用例全部通过，原文保持 202 比 203；改写题变为 153 比 128。</p><p class="note">原改写题配对精确检验 p ≈ 0.00086。题型共用表达模板，按探索性结果解读。</p></div>')
 +sec('轻微扰动与关闭记忆读取')
 +table(['评测条件',F,G,'解读'],[
 ('原文后附一个空格','199/204','201/204','均有少量退步'),
 ('删除原文末尾句号','201/204','203/204','差距很小'),
 ('关闭末层读取 · 原文','109/204','—','比完整 LateBind 少 93 题'),
 ('关闭末层读取 · 改写','89/204','—','比完整 LateBind 少 65 题'),
 ('关闭末层读取 · MBPP','2/126','—','比完整 LateBind 少 1 题')],'tight')
 +box('消融能说明什么','已训练的模型确实依赖末层读取。直接在推理时关闭它会改变内部表示，不能据此断言同参数、从头训练的无读取版本会差多少。'))
page(5,'Blind test','独立新题',title('96 道新题，只有一道分出胜负','先编题、核对参考解、冻结用例，再加载两份最终权重。模型只收到英文任务和函数签名。每题一次贪心生成，不提供示例、答案或测试反馈，也不重试。')
 +kpis([('LateBind','6 / 96','整题通过率 6.25%'),('Transformer','7 / 96','整题通过率 7.29%'),('两版都没解出','89 / 96','共同通过 6 道，只有 T 多解 1 道')])
 +sec('三种新任务，各 32 题')
 +table(['分组','挑战',F,G,'通过用例 L / T'],[
 ('A　数字外推','熟悉算式换数值范围','3 / 32','4 / 32','309 / 340'),
 ('B　规则组合','双条件、切片再变换等','3 / 32','3 / 32','281 / 291'),
 ('C　实用函数','列表、字符串与整数问题','0 / 32','0 / 32','65 / 106'),
 ('合计','每题 32 个用例','6 / 96','7 / 96','655 / 737')],'tight',[3])
 +note('每版共 3,072 个输入，用例通过率 21.32% 和 23.99%。以整题为单位，配对结果是 0 比 1 的单方通过，双侧精确 McNemar 检验 p = 1。没有证据表明任一版对这些新题更强。')
 +sec('盲测是如何完成的')
 +item(1,'与现有题面和代码做两轮查重','将新题与 63,357 条训练记录、78 道开发题、330 道留出题对照。排除规范化后相同的题面，以及变量名归一后语法树相同的参考函数体。查重保留常量，不能排除等价算法。')
 +item(2,'冻结题目、参考答案与输入','每题含固定边界值和按种子生成的随机输入。全部参考解先通过本批用例。A、B 组有意沿用部分熟悉的算子，C 组单独考察新实用函数。')
 +item(3,'隐藏模型标识并自动判分','用同一词表与签名生成，答案随机打乱。独立受限子进程只接收代码和用例，判完再与模型对应。作者已见原任务分布，本次采用项目内的离线匿名判分。')
 +box('失败原因','两版各有 72 道题输出了能运行却答案错误的程序，语法失败分别为 9 道和 8 道。B 组通过的 3 题都是字符串方法链，模型均省略了一个操作，但仍通过这批输入。不能据此认定它们掌握了完整的三步组合。','warn')
 +note('受限判分只接受单个 solve 函数、允许的内置函数和方法。每个输入限时 35 ms，输出值及类型须匹配。此处使用自建题库，不能换算成公开排行榜分数。'))
page(6,'Robustness','同题扰动',title('换一种说法有效，换一个变量名未必','以下复测沿用原 204 道组合题的目标逻辑，只改问题表述或同时改题面和签名中的变量名。每版每组均运行原用例和额外用例，共 8,340 次检查。这些题不计入 96 道新题。')
 +sec('第二套改写仍有增益')
 +table(['固定的复测组',F,G,'差值 / 百分点','仅 L / 仅 T'],[
 ('D　重排句式','155 / 204','140 / 204','+7.35','30 / 15'),
 ('E　改名 seq / txt / v','161 / 204','90 / 204','+34.80','77 / 6')])
 +'<p class="smalltxt">D 组把筛选条件提前，改写切片、算术等表达。LateBind 净增 15 题，配对精确检验 p ≈ 0.036，未做多重比较校正。E 组的 71 题净差中，仅求和与循环就贡献了 68 题。</p>'
 +row('相同任务，再换四套参数名')
 +bars([(lab,100*u/204,100*v/204) for lab,u,v in [('seq / txt / v',161,90),('arr / msg / t',165,167),('numbers / line / num',200,199),('records / buf / base',108,143),('z / z / z',0,0)]],fmt=lambda v:f'{v*204/100:.0f}/204',slot=43,x0=157)
 +note('顺序为列表、字符串、整数参数名。首行是已冻结的 E 组，下四行是在看到 E 组结果后追加的探索性测试。每行都使用相同的 204 个任务，不视为独立样本。')
 +sec('同一张清单，变量名变成 z 后两版都失手')
 +'<div class="caption">要求将列表 z 中的非零元素取相反数。两版都引用了签名中不存在的变量。</div>'
 +pair('def solve(z):\n    return [-x for x in arr if x != 0]','def solve(z):\n    return [-x for x in a if x != 0]')
 +box('结论边界','改名为 records / buf / base 时，Transformer 多解了 35 道；改为 numbers / line / num 时，两版只差一题。名称与题型的组合能改变胜负。现有证据不足以把 E 组的优势推广到所有参数绑定场景。','warn'))
def lookup(arr,key,group):return next(r['code'] for r in arr if r['set']==group and r['id']==key)
def rawpair(key):return pair(*(tasks[key][1][n]['code'] for n in names))
page(7,'Code review','实际生成代码',title('逐行看，模型究竟错在哪里','以下摘录均为实际生成的完整函数，包含题目提供的函数签名。原始输出未修复。选例用于解释行为，整体比例见前页与逐题记录。')
 +sec('01　LateBind 胜出　·　原包改写题 loop-15-17')
 +'<p class="caption">用循环对 items 中小于 5 的数逐一加 6 后求和。Transformer 交换了阈值和加数。</p>'
 +pair(lookup(l,'loop-15-17','reworded'),lookup(t,'loop-15-17','reworded'))
 +note('输入 [5] 时应为 0。LateBind 得到 0，Transformer 得到 10。')
 +sec('02　Transformer 胜出　·　新题 A12')
 +'<p class="caption">对 data 中小于 10 的每个数加 3 后求和。LateBind 把 10 写成了 0。</p>'
 +pair(*(tasks['A12'][1][n]['code'] for n in names),'LateBind　3 / 32 例','Transformer　32 / 32 例')
 +note('输入 [1] 时应为 4。LateBind 返回 0，Transformer 返回 4。这是 96 题中唯一分出胜负的一题。')
 +sec('03　两版共同失败　·　新题 B01')
 +'<p class="caption">保留同时满足正数、偶数两个条件的元素，按原顺序返回它们的平方。两版都漏掉偶数条件。</p>'
 +code('相同输出　·　各通过 6 / 32 例',tasks['B01'][1]['late']['code'])
 +note('输入 [1, 2, 3] 时应为 [4]。两版都返回 [1, 4, 9]。')
 +sec('04　原用例通过，追加用例失败　·　MBPP 412')
 +grid(code('两版相同输出　·　移除全部奇数',lookup(l,412,'mbpp')),'''<div class="smalltxt"><b>边遍历边删除会跳过相邻元素。</b><p>原来的 3 个测试全部通过。把输入换成 <code>[1, 3]</code>，删除 1 后，3 移到已经遍历过的位置，输出 <code>[3]</code>，预期为空列表。追加的 6 个例子仅通过 3 个。</p></div>''')
 +note('MBPP 子集各有 126 题，每题仅 3 个原始测试。这里的追测不回写原分数。完整输出、题目与单元测试见网页版和复现包。'))
def gpum(m):return [speed[str(b)][m] for b in [1,8,32,128]]
bs=[1,8,32,128]
page(8,'GPU performance','原始 S4000 实测',title('一张 S4000，四档并发均有提速','原始计时覆盖 4 档负载、2 个模型，每档交替顺序测 6 轮。固定长度测试衡量解码速度，另一组请求生成至结束标记，用来测实际完成量与响应时间。')
 +row('固定 48 步解码　·　全批 token/s')
 +bars([(f'{b} 路',u,v) for b,(u,v,diff) in zip(bs,gpum('tps'))],top=27000,fmt=lambda v:f'{v:,.0f}',slot=42,x0=67)
 +table(['并发','L 解码提升','L 请求/s','T 请求/s','请求提升','L / T 每步 ms'],[
 (b,f"+{r['tps'][2]:.1f}%",f"{r['request_s'][0]:.2f}",f"{r['request_s'][1]:.2f}",f"+{r['request_s'][2]:.1f}%",' / '.join(f"{gpu[str(b)][n]['ms_per_step']:.2f}" for n in names)) for b,r in [(b,speed[str(b)]) for b in bs]],'tight',[3])
 +note('固定测试以 26 个 token 的提示开始，不含预填充。每步时间为一次批量解码耗时，全批吞吐不能当作单人速度。两项吞吐指标的 24 对同轮比较中，LateBind 均更高。')
 +sec('从请求提交到完成　·　延迟单位 ms，越低越好')
 +table(['并发','首个 token L / T','P50 L / T','P95 L / T','P95 降幅','每版请求数'],[
 [b]+[' / '.join(f'{x:.2f}' for x in r[key][:2]) for key in ['ttft','p50','p95']]+[f"{-r['p95'][2]:.1f}%",6*b] for b,r in [(b,speed[str(b)]) for b in bs]],'tight',[3])
 +'<p class="smalltxt">128 路时的首个 token 等待时间从 18.07 ms 降到 13.93 ms。P95 从 143.56 ms 降到 121.64 ms。该档每轮配对的解码增益为 22.10% 至 22.20%，请求吞吐增益为 18.49% 至 19.98%。</p>'
 +sec('这组速度比较能支持什么结论？')
 +'<p class="smalltxt">复核 48 条原始记录，每版共 1,014 个请求。两版按轮使用相同提示，1,014 对生成文本逐一相同，均生成至结束标记。128 路每个输出平均 18.60 个 token，提速不能归因于某版提前结束。</p>'
 +box('测量边界','测速题来自训练池的短列表、求和和循环提示。采用单进程、同时到达、动态剔除已完成请求的批次。没有网络、持续到达或跨批排队，因此不能当作线上服务容量。单路 P95 仅有 6 个请求，解读时尤其谨慎。','warn'))
def cputable():
    a=[]
    for length in [26,256,1024,2000]:
        item=[length]
        for method,metric in [('matmul','tps'),('sdpa','tps'),('sdpa','prefill_ms')]:
            item.append(' / '.join(f'{u:.1f}' for u in lengths(method,length,metric)))
        item.append(' / '.join(f"{cpu['matmul'+str(length)][k][0]['cache']:,.0f}" for k in names))
        a.append(item)
    return a
page(9,'Memory & scaling','缓存与长输入复测',title('节省的是解码缓存，预填充仍有成本','把已有提示一次性送入模型称为预填充。后续逐 token 生成称为解码。LateBind 限制了后续需要保留的状态，但预填充仍需要处理整段输入。')
 +kpis([('S4000 · LateBind','335 KiB','每会话逻辑张量大小'),('S4000 · Transformer','925 KiB','同一位置，历史长度 74'),('每会话节省','63.8%','128 路合计约少 73.75 MiB')])
 +sec('用模型结构复核缓存')
 +table(['状态分量','公式（FP32，每元素 4 字节）','每会话'],[
 ('L　局部键值','2 层 × K/V 两组 × 64 位置 × 320 × 4 B','320 KiB'),
 ('L　递归状态','3 层 × 320 × 4 B','3.75 KiB'),
 ('L　提示记忆','9 槽 × 320 × 4 B','11.25 KiB'),
 ('T　全历史键值','5 层 × K/V 两组 × 74 位置 × 320 × 4 B','925 KiB')],'tight')
 +note('按缓存张量元素数求和，未包含权重、中间激活、分配器保留空间或切片背后的整个存储。不能推断实际显存或最大并发也会按相同比例改变。')
 +sec('独立 CPU 复测　·　改变提示长度和注意力实现')
 +table(['提示长度','原算子 token/s','SDPA token/s','SDPA 预填充 ms','缓存 KiB'],cputable(),'tight',[3])
 +note('每格按 LateBind / Transformer 排列。AMD EPYC 9V74，PyTorch 2.6.0+cpu，FP32，2 线程，单请求，固定 48 步解码。每组先预热 2 轮，再交替测 6 轮取中位数。合成重复提示只用于测速度。SDPA 使用 PyTorch 的缩放点积注意力接口。')
 +sec('长输入下，首个 token 与持续解码的取舍')
 +'<p>在 2,000 token 提示上，用 SDPA 时，LateBind 的后续解码为 210.4 token/s，Transformer 为 115.0 token/s。但 LateBind 的预填充需要 1,049 ms，Transformer 仅需 611 ms。短答案任务可能在预填充阶段就耗尽解码省下的时间。</p>'
 +'<p class="smalltxt">这组 CPU 复测与 S4000 原始报告分开解读。共享环境存在计时波动，接口变化也可能改变两版的相对表现。未在 S4000 上重新运行长提示测试或融合注意力基线。</p>'
 +box('可验证的上限','当前代码的位置上限仍是 2,048。缓存随长度变化的趋势在给定窗口内成立，不足以证明无限上下文、远距离检索正确性或任意长度下的速度。'))
page(10,'Decision & audit','结论与复现',title('保留解码设计，把下一轮押在新题上','如果目标是大量短请求，LateBind 有具体的性能依据。如果目标是把陌生的 Python 需求写成正确实现，当前两版都还需要改进。')
 +table(['判断','证据','结论强度'],[
 ('S4000 解码速度','四个负载档，24 轮配对全部领先','本机本实现可靠'),
 ('短请求并发','128 路每秒多完成约 140 个请求','不外推到线上'),
 ('题目换说法','两套改写净增 26 题和 15 题','有条件的优势'),
 ('参数绑定','换名组合后可从净胜 71 变为净负 35','依赖词形和题型'),
 ('陌生逻辑','96 道新题 6 比 7，MBPP 3 比 3','没有领先证据')],'left tight')
 +sec('V3 的三项优先实验')
 +item(1,'分离数字、变量名和运算角色','训练时对同一道题同时随机化形参和局部变量，用成对反例区分大于与大于等于、阈值与加数。对多位数做拆分编码消融，保持总参数量与训练预算对齐。')
 +item(2,'按算法家族留出，扩充边界和组合题','提高双条件、连续重复、空列表和多步骤变换的覆盖率。保留当前 96 题作回归测试，另建未参与调参的新盲测。开发集加入不同分布的程序，比较相同预算下的中间权重。')
 +item(3,'复核速度优势能否跨平台迁移','至少使用 3 个独立训练种子。比较全注意力、仅局部、仅递归、完整 LateBind 与从头训练的无读取版。用优化过的注意力基线复测不同长度、混合到达请求、首 token、P95 和峰值显存。')
 +sec('证据与复现索引')
 +'<p class="smalltxt">原始材料为用户提供的 <code>results.zip</code> 和 <code>weights.zip</code>。训练配置逐字一致，词表和推理代码与训练项目匹配。已核对 26,806 步日志、全部验证点和配对计时。CPU 重新生成的两版 1,068 份主评测输出与原包逐字一致，逐题复判也一致。</p>'
 +'<p class="smalltxt">独立盲测使用 Python 3.12.16、PyTorch 2.6.0+cpu、4 线程。数据来源为项目合成题、Google Research MBPP 与 NVIDIA OpenCodeInstruct 筛选数据。测评仅覆盖项目子集。复现包提供题库、固定输入、原始输出、脚本、哈希和计时记录，需配合原始压缩包使用。</p>'
 +'<div class="lite smalltxt"><b>复核路径</b>　网页版末尾可按题型、胜负和编号查找代码。复现包中 <code>observed/statistics.json</code> 保存原始结果复算值，<code>observed/predictions.jsonl</code> 保存 504 组独立生成记录。</div>'
 +note('题库 SHA-256　<span class="mono">fef6802da82eaef4d67ff586b37043476664ba784b0010ced79c45b23755a4f5</span>'))
loc=Path('..')
web=loc/'LateBind-Coder-V2-Explorer-rebuilt.html'
nav=''.join(f'<a href="#p{i}">{v}</a>' for i,v in [(1,'总览'),(3,'收敛'),(4,'泛化'),(5,'盲测'),(7,'代码'),(8,'并发'),(9,'缓存'),(10,'结论')])+'<a href="#cases">逐题查看 ↘</a>'
extra=Path('cases.html').read_text() if Path('cases.html').is_file() else ''
records=[]
def emit(g,key,task,u,v,ref=None):
    records.append(dict(g=g,id=str(key),task=task,l=u,t=v,ref=ref))
def one(r):return [r['ok'],r['code'],str(r['passed'])+'/'+str(r['cases'])+' · '+r.get('reason',r.get('result'))]
for x,y in zip(q,a):
    emit(x['group'],x['id'],x['task'],one(y['late']),one(y['transformer']),x['sig']+'\n'+x['body'])
for u,v in zip(l,t):
    emit(u['set'],u['set']+' · '+str(u['id']),u['task'],one(u),one(v))
dv={r['id']:r for r in su['transformer']['dev']}
for u in su['late']['dev']:
    v=dv[u['id']]
    emit('dev','dev · '+str(u['id']),u['task'],*[ [r['passed'],r['code'],''] for r in [u,v] ])
stress=lines((obs/'stress.jsonl').read_text())
other={(r['variant'],r['id']):r for r in stress if r['name']=='transformer'}
for u in [r for r in stress if r['name']=='late']:
    v=other[u['variant'],u['id']]
    emit('names',u['variant']+' · '+str(u['id']),u['task'],*[[r['status']=='pass',r['code'],f"{r['passed']}/{r['n']} · "+r['status']] for r in (u,v)])
assert len(records)==1932
extra=extra.replace('__RECORDS__',json.dumps(records,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026'))

web.write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LateBind-Coder V2 · 双模型实验报告</title><style>'+Path('style.css').read_text()+'</style></head><body><nav>'+nav+'</nav><main>'+''.join(parts)+'</main>'+extra+'</body></html>')
