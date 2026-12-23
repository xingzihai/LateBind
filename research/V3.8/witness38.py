"""Identify wrong-direction witnesses using only the frozen isolated equality test."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from judge38 import *

def witness(folder,label,dest):
    cmd=isolated()
    tasks=questions(label)
    normal=list(rows(folder/'scored'/f'{label}-normal.jsonl'))
    swap=list(rows(folder/'scored'/f'{label}-reverse.jsonl'))
    examples=[]
    for i in range(0,len(tasks),2):
        if not all(r['ok'] for r in normal[i:i+2]) or any(r['ok'] for r in swap[i:i+2]):continue
        a,b=tasks[i:i+2]
        assert a['mother']==b['mother'] and a['form']==b['form']
        codes=[r['code'] for r in swap[i:i+2]]
        for left,right in zip(a['tests'],b['tests'],strict=True):
            if left==right:continue
            assert left[0]==right[0]
            res=grade(cmd,[(codes[0],[right]),(codes[1],[left])])
            if not all(tag=='pass' and n==1 for tag,n in res):continue
            examples.extend(dict(id=r['id'],prompt=r['task'],normal=normal[i+j]['code'],swapped=codes[j],
                    args=left[0],expected=(left,right)[j][1],observed_swap=(right,left)[j][1])
                    for j,r in enumerate((a,b)))
            break
        if len(examples)>=6:break
    write(dest,examples)
if __name__=='__main__':witness(P(sys.argv[1]),sys.argv[2],P(sys.argv[3]))
