from formal import weights
from common import *
root=P(sys.argv[1])
assert len(list(P('scores').glob('*.jsonl')))==186 and not P('seal.json').exists()
arms=weights(root)
assert len(arms)==24
dump('seal.json',dict(weights=arms,confirm=read('splits.json')['confirm']['sha256'],
    command='.venv/bin/python -Bu research/V3.7/formal.py confirm',
    analysis='python3 -ISB judge.py score RAW SETS scores && python3 -B analyze37.py full',
    protocol=sha('PROTOCOL.md'),metrics={'primary':'confirm_both LV-LD and TV-TD 97.5%','secondary':'D-O, V-N, interaction, regression 95%'},
    scripts={s:sha(s) for s in ('formal.py','predict.py','models37.py','common.py','judge.py','analyze37.py')}))
