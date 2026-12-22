"""Render capacity, cost and distance tables from persisted measurements."""
import json
from shortcuts import REPORT
from memory_eval import choices,title

def read(name): return json.loads((REPORT/(name+'.json')).read_text())
def line(values): return '|'+ '|'.join(map(str,values))+'|'
def run():
    doc=['# 有界写入实测','',
        '固定 read 种子 11。开发 1532 问，确认 1536 问。表中准确率为百分比。问答质量用批处理预填后逐字重放写入，时延用单请求逐字执行整个前缀和自由解码。两者分别计量，不以批处理临时内存冒充有界推理。全量一行按 64 字列出地址存储示例，真实持久存储随正文长度增长。','',
        'M 表示学习优先级，F 表示先入先出。键、载荷和索引列为字节，末列为每秒完全匹配请求数。另计 8192 字节递归状态、每槽 4 字节优先级、8 字节时钟。路由权重 1028 字节跨请求共享。INT8 键含每槽一个 FP32 缩放。临时展开的 FP32 读出、候选路径和归一化缓冲也占用内存。','']
    for h in ('token','span'):
        dev=read('slots-'+h+'-dev')
        conf=read('slots-'+h+'-confirm')
        perf=read('latency-'+h)
        doc+=['## '+h,'','|策略及槽数|开发|确认|确认双对|键|载荷|索引|预填 ms|解码 ms|端到端 P50|P95|答对/秒|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for spec in choices():
            k=title(*spec)
            policy,n,prec=spec
            name=('M' if policy=='learned' else 'F')+str(n if n is not None else '全量')+{'float32':'','float16':' FP16','int8':' INT8'}[prec]
            a=dev['scores'][k]
            b=conf['scores'][k]
            s=b['allocation']
            p=perf['timings'][k]
            doc.append(line([name,*['%.2f'%(100*x) for x in [a['accuracy'],b['accuracy'],b['pairs']]],
                s['address'],s['content'],s['index'],*['%.2f'%p[f] for f in ['prefill_med_ms','decode_med_ms','e2e_p50_ms','e2e_p95_ms','correct_s']]]))
        doc+=['',f"开发评估、确认评估、计时进程的峰值常驻内存分别达到 {dev['peak_kib']/1024:.1f}、{conf['peak_kib']/1024:.1f}、{perf['peak_kib']/1024:.1f} MiB。计时与开发评测同进程，峰值含之前的评估。",'']
    doc+=['时延按毫秒计。固定开发集前 24 问覆盖 12 种题型，但只来自最先构造的短姓名和熟悉句式样本。每个配置预热一问，随后同题随机打乱运行顺序。预填和解码分列中位数，二者之和未必等于端到端中位数。并发训练期间的机器负载不固定，不据此宣称吞吐领先。','',
        '## 加长干扰段','',
        '追加开发诊断。按题型、句式和姓名池各抽两对，共 192 问。固定一次训练的片段模型。向开头或结尾加同一组 68 字或 204 字天气和景物描写。每格为正确数及原本答对题目仍正确的比例。压力测试刻意重复相同文字，只用于测试，不计训练量。','',
        '|干预|全量|F8|M8|M32 INT8|F64|','|---|---:|---:|---:|---:|---:|']
    data=read('distance')['scores']
    for k in ['clean','prefix-68','suffix-68','prefix-204','suffix-204']:
        doc.append(line([k,*[f"{v['hits']} ({100*v['retained']:.1f}%)" for spec in ['fifo-all-float32','fifo-8-float32',
                       'learned-8-float32','learned-32-int8','fifo-64-float32'] for v in [data[k][spec]]]]))
    doc+=['','## 衰减系数消融','',
           '每格为答对数，分母 192。第一批沿用上表开发题。第二批与第一批故事组无交集，仍取自开发集。12 条独立游客行程包含 24 个城市，与中性段同长，均为 204 字。所有试验都固定 read 片段、种子 11、8 个 FP32 学习槽，仅改逐字优先级保留系数。未将最佳参数回填到确认集。','',
           '|批次|干预|0.985|0.997|1.000|','|---|---|---:|---:|---:|']
    for key in ('decay','places'):
        r=read(key)['scores']
        for name,v in r.items():
            if key=='decay':
                assert v['0.985']==data[name]['learned-8-float32']
            doc.append(line([key,name,*[v[k]['hits'] for k in ['0.985','0.997','1.0']]]))
    doc+=['','置前时，较短的保留窗口可以排挤先到的错误行程。置后时需要保护早到的有效信息。固定半衰期存在冲突。这个对照没有直接训练自适应保留，也不能区分城市名称、句式和词汇多样性各自的影响。']
    (REPORT.parent/'MEMORY.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__': run()
