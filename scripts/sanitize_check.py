"""Scan release files, including decoded gzip CSV and checkpoint contents."""
from pathlib import Path
import gzip, io, json, re, sys, zipfile, subprocess, ast
ROOT=Path(__file__).resolve().parents[1]
patterns={
    'local path': rb'/(?:mnt/da' + rb'ta|home/|Users/|tmp/|root/)|[A-Z]:\\Users\\',
    'private account': b'yongan-'+b'admin-2',
    'private email': rb'@[a-z.]*q'+rb'q\.com\b',
    'access token': rb'(?:gh[pousr]_|github_pat_|glpat-|sk-(?:proj-)?|xox[baprs]-)[a-zA-Z0-9_-]{18,}|AKIA[0-9A-Z]{16}',
    'private key': rb'-----BEGIN [A-Z ]*PRIVATE '+rb'KEY-----',
    'credential': rb'(?:token|password|api[_-]?key|secret)\s*[:=]\s*["\x27][^\s"\x27]{8,}|https?://[^/\s]+:[^/\s]+@',
    'bearer': rb'Bearer\s+[a-zA-Z0-9._-]{20,}'
}

def files():
    if (ROOT/'.git').exists():
        paths=subprocess.check_output(['git','ls-files','-co','--exclude-standard','-z'],cwd=ROOT)
        return [ROOT/p.decode() for p in paths.split(b'\0') if p]
    return [p for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).parts[0] not in
            ('runs','private','output','.venv') and '__pycache__' not in p.parts]

def main():
    paths=files()
    errors=[]
    for path in paths:
        name=path.relative_to(ROOT).as_posix()
        if path.is_symlink() or re.search(r'(^|/)(private|runs|data/mseel|output)/|well[12](_train|_val)?\.(csv|parquet)|\.pem$|(^|/)\.env',name,re.I):
            errors.append((name,'restricted file'))
            continue
        raw=path.read_bytes()
        if path.suffix=='.gz':
            raw=gzip.decompress(raw)
        if path.suffix=='.json':
            json.loads(raw)
        if path.suffix=='.py':
            ast.parse(raw,filename=name)
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                raw+=b'\n'.join(z.read(k) for k in z.namelist())
        raw=name.encode()+b'\n'+raw
        for key,pattern in patterns.items():
            if re.search(pattern,raw,re.I):
                errors.append((name,key))
    if errors:
        for e in errors:
            print(*e,file=sys.stderr)
        raise SystemExit(1)
    print(f'PASS {len(paths)} files, zero matches for restricted paths, credentials and raw external logs')

if __name__=='__main__':
    main()
