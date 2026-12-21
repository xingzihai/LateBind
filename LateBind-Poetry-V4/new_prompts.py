"""Fresh post-calibration audit. All eligible held-out seven-character openings, first encounter only."""
from metrics import *
torch.set_num_threads(1)
db=corpus();name=names[1]
whole,lines=voccopy('',db)
prompts=list(dict.fromkeys(t[:7] for t in db['test'][name] if t[:7] not in lines and set(t[:7])<=set(I)))
allrows=[['首句','V3','V4','V3韵位通过','V4韵位通过']]
a,b=load3(),load4()
for i in range(0,len(prompts),64):
    start=prompts[i:i+64]
    left,right=[batch(net,name,start,seed=22010+i) for net in (a,b)]
    for p,u,v in zip(start,left,right):
        allrows.append([p,u.text,v.text,classify(u.text,name,whole,lines)[1],classify(v.text,name,whole,lines)[1]])
print(len(allrows)-1,[sum(r[j] for r in allrows[1:]) for j in (3,4)])
write_csv('new-prompts.csv',allrows)
