import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sel={}
for w in ('16B','well1','well2','16A','56','78B'):
    d=D/w
    m=json.loads((d/'choice.json').read_text())
    runs=json.loads((d/'neural.json').read_text())
    assert runs['choice']==sha(d/'choice.json')
    assert m['config']==m['criteria'].index(min(m['criteria']))
    assert [z['seed'] for z in runs['runs']]==[17,41,73]
    for z in runs['runs']:
        assert z['code']==sha(D/'model3.py') and z['config']==m['config'] and sha(d/z['file'])==z['sha256']
    sel[w]=dict(split=m['split']['wells'],config=m['config'],options=m['configs'],criteria=m['criteria'],dev=m['dev'],
        choice=sha(d/'choice.json'),neural=sha(d/'neural.json'),code=sha(D/'model3.py'),trainer=sha(D/'train.py'))
out=(json.dumps(sel,indent=2)+'\n')
if (D/'selection.json').exists():assert (D/'selection.json').read_text()==out
else:(D/'selection.json').write_text(out)
print('LOCKED',[(k,m['config']) for k,m in sel.items()])
