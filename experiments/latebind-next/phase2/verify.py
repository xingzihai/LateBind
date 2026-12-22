from shortcuts import *
from common import digest
import json
gold=json.loads((ROOT/'modern/reports/paired.json').read_text())['weights']
out={}
for name,sha in gold.items():
    stem='pointer-'+name.removesuffix('-11')
    path=RUN/(stem+'.npz')
    out[name]=dict(sha256=digest(path),identical=digest(path)==sha)
    assert out[name]['identical'],name
    if (RUN/(stem+'.json')).exists():
        assert json.loads((RUN/(stem+'.json')).read_text())==json.loads((ROOT/'modern/reports'/(stem+'.json')).read_text())
print(out)
write(REPORT/'restored.json',out)
