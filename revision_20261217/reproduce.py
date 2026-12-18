"""Rebuild the validation and archive statistics from a full PdSB checkout."""
from pathlib import Path
import os, tempfile, shutil, tarfile, subprocess, sys
src=Path(__file__).resolve().parent
repo=src.parent
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    a=work/'analysis'
    shutil.copytree(src/'analysis',a)
    shutil.copytree(src/'raw',a/'pu1_20261217_061647')
    with tarfile.open(a/'PdSB_R1_20261217.tar.gz','w:gz') as t:
        t.add(src/'gpu',arcname='PdSB_R1_20261217')
    for sub in ('archive','tables'):
        shutil.copytree(src/sub,work/sub)
    for n in ['SHA256SUMS.txt','code/analyze.py','code/maxkcut.py','code/plans.py']+['code/results/'+k+'/runs.jsonl' for k in 'E1 E1v E2 E2L E3 E3v E4 E4L'.split()]:
        dest=work/'PdSB'/n
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(repo/n,dest)
    shutil.copytree(repo/'certificates',work/'PdSB/certificates')
    shutil.copyfile(src/'analysis/replay.py',work/'replay.py')
    subprocess.run([sys.executable,'-B','replay.py'],cwd=work,check=True)
