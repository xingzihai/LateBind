"""Deterministic lossless Chinese character + frequent bigram tokenizer."""
from collections import Counter
from common import RUN, read, write, digest
import json

PAD,BOS,EOS,CTX,Q,A,TURN,END=range(8)
SPECIAL=['pad','bos','eos','context','question','answer','turn','end_answer']
BYTE=8
START=264
V=8192

def texts(split):
    for r in read(RUN/(split+'.jsonl')):
        yield r['text']
        for q in r.get('qa',[]):
            if isinstance(q,dict):
                yield q['q']
                yield q['a'][0]
            else:
                yield from q

class Codec:
    def __init__(self,tokens):
        self.tokens=tokens
        assert len(tokens)==len(set(tokens))==V-START
        self.ids={x:i+START for i,x in enumerate(tokens)}

    @classmethod
    def load(cls):
        meta=json.loads((RUN/'vocab.json').read_text())
        assert meta['special']==SPECIAL and meta['byte_offset']==BYTE
        return cls(meta['tokens'])

    def encode(self,s):
        out=[]
        i=0
        while i<len(s):
            if i+1<len(s) and (idx:=self.ids.get(s[i:i+2])) is not None:
                out.append(idx)
                i+=2
            else:
                c=s[i]
                if c in self.ids: out.append(self.ids[c])
                else: out.extend(BYTE+b for b in c.encode('utf8'))
                i+=1
        return out

    def decode(self,seq,strict=True):
        out=bytearray()
        for i in seq:
            if not 0<=i<V: raise ValueError('invalid id')
            if i>=START: out.extend(self.tokens[i-START].encode())
            elif i>=BYTE: out.append(int(i)-BYTE)
            elif strict: raise ValueError('control id in plain text')
        return out.decode('utf8','strict' if strict else 'replace')

def fit():
    chars,pairs=Counter(),Counter()
    for split in ['train','scenes-train']:
        for s in texts(split):
            chars.update(s)
            pairs.update(a+b for a,b in zip(s,s[1:]) if '\u4e00'<=a<='\u9fff' and '\u4e00'<=b<='\u9fff')
    def ranked(d): return sorted(d,key=lambda x:(-d[x],x))
    singles=ranked(chars)[:6400]
    allowed=set(singles)
    both=[p for p in ranked(pairs) if set(p)<=allowed][:V-START-len(singles)]
    codec=Codec(singles+both)
    write(RUN/'vocab.json',dict(special=SPECIAL,byte_offset=BYTE,tokens=codec.tokens,
          training=[digest(RUN/(s+'.jsonl')) for s in ('train','scenes-train')]))
    return codec,len(singles),len(both)

def audit(codec,split):
    chars=count=byte_count=n=0
    for s in texts(split):
        ids=codec.encode(s)
        assert codec.decode(ids)==s
        chars+=len(s)
        count+=len(ids)
        n+=1
        byte_count+=sum(BYTE<=i<START for i in ids)
    return dict(texts=n,chars=chars,tokens=count,byte_tokens=byte_count,
                byte_fraction=round(byte_count/count,6),chars_per_token=round(chars/count,5))

if __name__=='__main__':
    codec,n,m=fit()
    splits=['train','scenes-train','tune','scenes-tune','public_dev','dialog_dev','scenes-challenge']
    stats=dict(size=V,chars=n,bigrams=m,special=BYTE,bytes=256,sha256=digest(RUN/'vocab.json'),
               splits={s:audit(codec,s) for s in splits})
    write(RUN/'tokenizer.json',stats)
    print(json.dumps(stats,indent=1))
