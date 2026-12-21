"""Build release catalog. Run from repo root with the verified directory of release archives."""
from pathlib import Path as P
import hashlib,json,zipfile,sys,re
D=P('research/V3.4')
root=P(sys.argv[1])
experiments=json.loads((D/'metrics/experiment_summary.json').read_text())
def hashstream(f):return hashlib.file_digest(f,'sha256').hexdigest()
def sha(p):
    with p.open('rb') as f:return hashstream(f)
def key(file,name):
    if file.startswith('V2-'):return 'V2'
    if 'v100-r0' in name:return 'R0'
    if 'v100-pilot' in name:return 'P0' if '/control/' in name else 'P1'
    if 'formal-s2702' in name:
        return {'control':'C0','candidate':'V30','span':'V31'}[name.split('/')[2]]
    if name.startswith('runs/v3'):
        return name[5:8].upper()+('-'+name.split('/')[2][-4:] if 'seed-' in name else '')
    return None
assets=[]
url='https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/'
for p in sorted(root.glob('*.zip')):
    item=dict(name=p.name,bytes=p.stat().st_size,sha256=sha(p),url=url+p.name,experiments=[],members=[])
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for m in z.infolist():
            name=m.filename
            assert not name.startswith('/') and '..' not in P(name).parts
            with z.open(m) as stream:digest=hashstream(stream)
            f=dict(path=name,bytes=m.file_size,sha256=digest)
            if name.endswith('.pt'):
                k=key(p.name,name)
                e=experiments[k]
                f.update(experiment=k,model=P(name).stem if P(name).stem in ['late','transformer','base','noloss'] else 'all arms',
                        version=e['version'],seed=e['seed'],training_device=e['device'],budget_tokens=e['budget_tokens'],
                        checkpoint_tokens=int(P(name).stem.split('-')[1]) if P(name).stem.startswith('snapshot-') else e['seen'])
                if k not in item['experiments']:item['experiments'].append(k)
                if k!='V2':
                    assert digest==sha(P(name)),name
                    su=json.loads((P(name).parent/'summary.json').read_text())
                    assert su.get('sha256',{}).get(P(name).name,digest)==digest
            item['members'].append(f)
    assets.append(item)
print(len(assets),sum(x['bytes'] for x in assets))
manifest=dict(schema=1,repository='https://github.com/xingzihai/LateBind',branch='coder-v3.4',tag='coder-v3.4-research',
            parent_v2='f5224320bfd6cdacc54037c6b1c5b8d16f2036d2',hash='SHA-256',size_unit='byte',
            total_bytes=sum(x['bytes'] for x in assets),release=assets,source_tree_checksums='SHA256SUMS',
            training_runs='metrics/experiment_summary.json',restore='ASSETS.md')
(D/'assets_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
(D/'RELEASE_SHA256SUMS').write_text(''.join(f"{i['sha256']}  {i['name']}\n" for i in assets))
t=['# Release 逐包索引','[恢复说明](ASSETS.md) · [逐文件字节数与哈希](assets_manifest.json) · [可直接校验的清单](RELEASE_SHA256SUMS)',
    '| 实验编号 | 直接下载 | 字节 | SHA-256 |','|---|---|---:|---|']
for a in assets:t.append('| '+', '.join(a['experiments'])+' | ['+a['name']+']('+a['url']+') | '+str(a['bytes'])+' | `'+a['sha256']+'` |')
(D/'DOWNLOADS.md').write_text('\n\n'.join(t[:2])+'\n\n'+'\n'.join(t[2:])+'\n')
