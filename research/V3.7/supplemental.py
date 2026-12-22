"""Materialize a separate F-only driver from the frozen P1 code, with fail-closed replacements."""
from common import *
def variant(base):
    dest=base/'research/V3.7'
    dest.mkdir(exist_ok=True,parents=True)
    old=dest.parent/'V3.6'
    if not old.exists():old.symlink_to(OLD,target_is_directory=True)
    replacements={'common.py':[("['hashes']['M']","['hashes']['F']")],
        'queue37.py':[("['P1','O','mix']","['P1']")],
        'formal.py':[("for phase,kinds in ARMS.items():","for phase,kinds in [('P1', ARMS['P1'])]:")]}
    for name in ['common.py','models37.py','stream37.py','graph37.py','train37.py','queue37.py','formal.py','predict.py','splits.json']:
        t=(HERE/name).read_text()
        for before,after in replacements.get(name,[]):
            assert before in t
            t=t.replace(before,after)
        (dest/name).write_text(t)
    (base/'logs').mkdir(exist_ok=True)
    for name in ['dev.jsonl','train.jsonl','novel34.jsonl','gate.json']:
        p=base/name
        if not p.exists():p.symlink_to(P('..')/name)
if __name__=='__main__':variant(P('supplement'))
