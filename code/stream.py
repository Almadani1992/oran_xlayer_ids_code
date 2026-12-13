import sys, shutil
from remotezip import RemoteZip
z,m=sys.argv[1],sys.argv[2]
with RemoteZip(f'https://zenodo.org/records/18923275/files/{z}?download=1') as r, r.open(m) as f:
    try: shutil.copyfileobj(f, sys.stdout.buffer, 1<<20)
    except BrokenPipeError: pass
