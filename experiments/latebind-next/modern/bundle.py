"""Bundle four selected FP32 inference snapshots and the vocabulary. No raw data."""
import argparse, hashlib, json, zipfile
from common import RUN, digest
from decode import choose, load
from net import CFG

def pack(dest):
    files={'vocab.json':RUN/'vocab.json'}
    info={}
    for mode in CFG['models']:
        path,meta=choose(mode)
        params=load(path)
        assert sum(v.size for v in params.values())==6951168
        files[mode+'.npz']=path
        info[mode]=meta
    manifest=dict(checkpoints=info,vocab_size=CFG['vocab'],parameters_each=6951168,
        precision='FP32',optimizer_included=False,seed=11,inputs_each=CFG['pilot_tokens'],
        sha256={k:digest(p) for k,p in files.items()},
        repository='https://github.com/xingzihai/LateBind/tree/research/latebind-next/experiments/latebind-next/modern',
        example="LATEBIND_RUN=/path/to/unpacked python modern/decode.py read '白塔在湖心亭与石桥之间。' '谁在中间？' --weights /path/to/unpacked/read.npz")
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        for name,path in files.items(): z.write(path,name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest['sha256'].items())
    print('verified',dest,digest(dest))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    pack(p.parse_args().archive)
