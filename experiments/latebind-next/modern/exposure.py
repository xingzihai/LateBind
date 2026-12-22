"""Character and token support of independent short answers, not a performance metric."""
from collections import Counter
import numpy as np
from tokenizer import Codec, A, END
from common import RUN, write
from evaluate import examples
from decode import prompt

def counts():
    # All answer start and end markers are structural. Records never cross block boundaries.
    data=np.load(RUN/'packed.npy',mmap_mode='r')
    spans=[]
    for row in data:
        starts,=np.where(row[:,0]==A)
        ends,=np.where(row[:,1]==END)
        assert len(starts)==len(ends)
        for x,y in zip(starts,ends):
            assert y>x and row[x,2]==row[y,2] and (row[x:y,1]>=8).all()
            spans.append(tuple(row[x:y,1]))
    return Counter(spans)

def has_span(seq,part):
    return any(seq[i:i+len(part)]==part for i in range(len(seq)-len(part)+1))

def run():
    c=Codec.load()
    train=counts()
    targets={t for answer in train for t in answer}
    freq=Counter(t for answer,count in train.items() for t in answer for _ in range(count))
    summary=dict(packed_answers=sum(train.values()),unique_answers=len(train),
                 unique_answer_tokens=len(targets),top_token_occurrences=max(freq.values()))
    for split in ['scenes-train','scenes-tune','scenes-challenge','tune','public_dev']:
        all_rows=Counter()
        for r in examples(split):
            name=r['refs'][0]
            if name in ('信息不足','证据冲突'): continue
            ids=c.encode(name)
            view=prompt(c,r['text'],r['q'])[1]
            all_rows.update(dict(questions=1,exact_seen=int(tuple(ids) in train),
                any_unseen_token=int(not set(ids)<=targets),single_token=int(len(ids)==1),
                tokens=len(ids),in_view=int(name in view),
                token_span=int(has_span(c.encode(view),ids))))
        n=all_rows['questions']
        summary[split]=dict(all_rows,mean_tokens=all_rows['tokens']/n)
    write(RUN/'exposure.json',summary)
    print(summary)

if __name__=='__main__': run()
