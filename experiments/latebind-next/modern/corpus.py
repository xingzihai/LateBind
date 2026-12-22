"""Build article-level splits. Keep upstream dev intact and separate from tuning."""
import collections, json, re, unicodedata, zipfile
from common import RUN, RAW, digest, key, write, dump
from fetch import fetch

def clean(s):
    return ' '.join(unicodedata.normalize('NFC', s).split())

def canon(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())

def private(s):
    return bool(re.search(r'(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dXx])\b|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',s))

def terms(s):
    t = canon(s)
    return {t[i:i+5] for i in range(len(t)-4)}

def articles(file,stats):
    for item in json.loads((RAW/file).read_text())['data']:
        for p in item['paragraphs']:
            t = clean(p['context'])
            if len(canon(t)) < 25 or private(t):
                stats['excluded_article']+=1
                continue
            qs=[]
            for x in p['qas']:
                q=clean(x['question'])
                answers=list(dict.fromkeys(clean(a['text']) for a in x['answers']))
                keep=[a for a in answers if a and a in t]
                stats['unmatched_distinct_answer_strings']+=len(answers)-len(keep)
                if q and keep and not private(q):
                    qs.append(dict(id=x['id'],q=q,a=keep))
                else:
                    stats['discarded_question']+=1
            yield dict(id=p['id'],src='cmrc',text=t,title=clean(item['title']),qa=qs)

def extra():
    for i,line in enumerate((RAW/'zh_gsdsimp-ud-train.conllu').read_text().splitlines()):
        if line.startswith('# text = '):
            t=clean(line[9:])
            if len(canon(t))>=12 and not private(t):
                yield dict(id='ud-'+str(i),src='ud',text=t,qa=[])

def chats():
    with zipfile.ZipFile(RAW/'crosswoz-val.zip') as f:
        raw=json.loads(f.read('val.json'))
    for i,record in enumerate(raw.values()):
        messages=[('顾客' if x['role']=='usr' else '客服')+'：'+clean(x['content']) for x in record['messages']]
        t=re.sub(r'[\d -]{7,}', '（号码）','\n'.join(messages))
        if not private(t):
            yield dict(id='dialog-'+str(i),src='crosswoz',text=t,qa=[])

def build():
    fetch(offline=True)
    stat=collections.Counter()
    groups={'public_dev':list(articles('cmrc2018_dev.json',stat)),
            'dialog_dev':list(chats()),'tune':[],'train':[]}
    for row in articles('cmrc2018_train.json',stat):
        # Never assign a normalized title to two internal splits.
        ident=canon(row['title']) or row['id']
        split='tune' if int(key('next1/'+ident)[:8],16)%10==0 else 'train'
        groups[split].append(row)
    groups['train'].extend(extra())
    # Process protected sets first. Exact inverted index, no hash sampling.
    seen,titles,questions=set(),set(),set()
    index=collections.defaultdict(list)
    sizes=[]
    manifest={}
    for split,rows in groups.items():
        out=[]
        for row in rows:
            title=canon(row.get('title',''))
            s=row['text']
            sig=key(canon(s))
            if sig in seen or (title and title in titles):
                stat[split+'_exact_or_title']+=1
                continue
            sh=terms(s)
            hits=collections.Counter(i for t in sh for i in index.get(t,()))
            # Reject Jaccard >= .8 or >=90% containment of a 25+ shingle fragment.
            if any(5*n>=4*(len(sh)+sizes[i]-n) or
                   (min(len(sh),sizes[i])>=25 and 10*n>=9*min(len(sh),sizes[i]))
                   for i,n in hits.items()):
                stat[split+'_near']+=1
                continue
            seen.add(sig)
            if title: titles.add(title)
            if split=='train':
                old=len(row['qa'])
                row['qa']=[q for q in row['qa'] if canon(q['q']) not in questions]
                stat['duplicate_questions_removed']+=old-len(row['qa'])
            else:
                questions.update(canon(q['q']) for q in row['qa'])
            for t in sh: index[t].append(len(sizes))
            sizes.append(len(sh))
            out.append(row)
        path=RUN/(split+'.jsonl')
        dump(path,out)
        manifest[split]=dict(records=len(out),sources=dict(collections.Counter(x['src'] for x in out)),
             chars=sum(len(x['text']) for x in out),questions=sum(len(x['qa']) for x in out),sha256=digest(path))
    result=dict(splits=manifest,filter_counts=dict(stat))
    write(RUN/'corpus.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    build()
