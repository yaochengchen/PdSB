"""Run from a clean extraction of Supplement.zip. CPU only."""
from pathlib import Path
import hashlib, os, sys, subprocess, json, csv, math
os.chdir(Path(__file__).resolve().parent)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
frozen=Path('analysis/pu1_20261217_061647/frozen.json')
for name,h in json.loads(frozen.read_text())['inputs'].items():
    p=Path('PdSB/code/results')/name/'runs.jsonl'
    assert sha(p)==h,p
for s in ['archive.py','finish.py']:
    subprocess.run([sys.executable,'-B',s],cwd='analysis',check=True)
assert json.loads(frozen.read_text())==json.loads(Path('analysis/kit/frozen.json').read_text())
def eq(a,b):
    if a==b:return True
    try:
        x,y=float(a),float(b)
        return (math.isnan(x) and math.isnan(y)) or math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-14)
    except ValueError:return False
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
count=0
for sub in ('archive','tables'):
    for f in Path(sub).glob('*.csv'):
        a,b=rows(f),rows(Path('analysis/R1')/f)
        assert len(a)==len(b),f
        for i,(x,y) in enumerate(zip(a,b)):
            assert len(x)==len(y) and all(eq(s,t) for s,t in zip(x,y)),(f,i,x,y)
        count+=1
print('REPRODUCED',count,'CSV files')

