"""Keep every generated candidate, its generation settings and exact-copy diagnostics."""
from metrics import *
tests=[
('五言四句','山居','清幽','山泉竹闲','',.74),
('七言四句','送别','惆怅','柳舟酒归','',.77),
('五言八句','秋夜','清幽','秋月霜灯','',.72),
('七言八句','怀古','豪迈','台江古今','',.78),
('浣溪沙','江南','惆怅','雨花舟归','',.73),
('菩萨蛮','相思','惆怅','花月灯梦','',.73),
('西江月','山居','清幽','松溪竹闲','',.78),
('鹧鸪天','送别','惆怅','酒别雁归','',.73),
('如梦令','春景','明快','春花燕归','',.77),
('蝶恋花','相思','惆怅','柳风书梦','',.73),
('天净沙','秋夜','清幽','秋月雁家','',.70),
('山坡羊','怀古','惆怅','城山古今','',.74),
('五言四句','思乡','惆怅','月雁客归','明月照高楼',.77),
('七言四句','江南','清幽','雨柳舟归','小桥流水映斜阳',.73),
('浣溪沙','相思','惆怅','柳雨花归','一夜春风过小楼',.72),
('如梦令','秋夜','清幽','月霜雁归','昨夜西风吹雨',.74),
('天净沙','江南','清幽','雨桥舟家','小桥流水桃花',.76),
('天净沙','江南','清幽','江雨舟家','',.77),
('山坡羊','山居','清幽','松泉竹闲','',.71)]
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('version',choices=['V3','V4'])
    parser.add_argument('--threads',type=int,default=2)
    a=parser.parse_args()
    torch.set_num_threads(a.threads)
    m=load4() if a.version=='V4' else load3()
    whole,_=voccopy('',corpus())
    lines={l for t in whole for l in re.findall('[一-鿿]{4,}',t)}
    plans=[['组号','候选序号','模式','动笔前','首句后']]
    rows=[['组号','候选序号','模式','体裁','主题','情绪','意象','首句','温度','随机种子','启发式分','整篇匹配训练集','训练集相同句（至少4字）','输出']]
    for index,(name,theme,mood,plan,prompt,temp) in enumerate(tests):
        for guided in ([False,True] if index in (0,1,5,8,10,15,16) else [False]):
            writers=batch(m,name,[prompt]*32,theme,mood,plan=plan,temp=temp,seed=880+index,guided=guided)
            for j,w in enumerate(writers):
                if hasattr(w,'before'):plans.append([index,j,'辅助' if guided else '直接',w.before,w.after])
                same=' / '.join(x for x in re.findall('[一-鿿]{4,}',w.text) if x!=prompt and x in lines)
                rows.append([index,j,'辅助' if guided else '直接',name,theme,mood,plan,prompt,temp,880+index,w.score(),int(w.text in whole),same,w.text])
        print(index,writers[0].text,flush=True)
    if a.version=='V4':write_csv('plans.csv',plans)
    write_csv(a.version+'-gallery.csv',rows)
