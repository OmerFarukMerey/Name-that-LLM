"""ntl-ioprobe: how fast the Kimi-K3 segments (xerneas/kimik3-q1-ntl-segs-a/b/c) read from the input mount, next to the
GLM-5.3 mirrors the 0.720's V1 stage streams. ntl-k3check read K3 seg00 (17.5 GB) in 56 s but seg01 (20 GB) in 504 s
inside ntl-segrun; this separates the mount from the runner. Per file, on disjoint byte ranges (no page-cache reuse):
one thread of 8 MiB reads, 16 threads of 32 MiB preads, and an mmap page walk; each measure stops after a time cap
and reports MB/s so far. CPU session (no GPU quota), internet off, private.

    python kaggle/glmll/build_ioprobe.py      # writes kaggle/glmll/ntl-ioprobe/
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "ntl-ioprobe"
V2 = True   # version 2: page cache after a sequential read, concurrent readers, local disk speed
SEGS = ["xerneas/kimik3-q1-ntl-segs-a", "xerneas/kimik3-q1-ntl-segs-b", "xerneas/kimik3-q1-ntl-segs-c"]
GLM = ["jamesliebel/glm53-iq3xxs-segs-a-mirror", "jamesliebel/glm53-flash-iq3xxs-segs-mirror"]

RUN = r'''import glob, json, mmap, os, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
subprocess.run('free -g; df -h /kaggle/input /kaggle/temp /tmp 2>/dev/null; mount | grep -i input | head -5; nproc',
               shell=True)
MB, GiB = 2**20, 2**30
k3 = sorted(glob.glob('/kaggle/input/**/kimik3-q1-seg*-of-23-*.gguf', recursive=True))
glm = sorted(p for p in glob.glob('/kaggle/input/**/*.gguf', recursive=True) if 'kimik3' not in p)
print(len(k3), 'K3 segments;', len(glm), 'GLM files', flush=True)
files = [('k3', p) for p in [k3[0], k3[1], k3[2], k3[12], k3[22]]] + [('glm', p) for p in glm[:1] + glm[-1:]]
CAP = 90.0
res = []


def seq(path, off, size):
    t, n = time.time(), 0
    with open(path, 'rb', buffering=0) as f:
        f.seek(off)
        while n < size and time.time() - t < CAP:
            b = f.read(8 * MB)
            if not b:
                break
            n += len(b)
    return n, time.time() - t


def par(path, off, size, threads=16, chunk=32 * MB):
    t, done, lock = time.time(), [0], threading.Lock()
    fd = os.open(path, os.O_RDONLY)

    def one(o):
        if time.time() - t > CAP:
            return
        b = os.pread(fd, chunk, o)
        with lock:
            done[0] += len(b)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(off, off + size, chunk)))
    os.close(fd)
    return done[0], time.time() - t


def walk(path, off, size):
    t, n = time.time(), 0
    with open(path, 'rb') as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for o in range(off, off + size, 4096):
            m[o]
            n += 4096
            if (n & (64 * MB - 1)) == 0 and time.time() - t > CAP:
                break
        m.close()
    return n, time.time() - t


for kind, p in files:
    size = os.path.getsize(p)
    r = dict(kind=kind, file=os.path.basename(p), gib=round(size / GiB, 1))
    plan = [('seq', seq, 0, 4 * GiB), ('par16', par, 4 * GiB, 8 * GiB), ('mmap', walk, 12 * GiB, 2 * GiB)]
    for tag, fn, off, n in plan:
        if off + n > size:
            n = max(size - off, 0)
        if n <= 0:
            continue
        got, s = fn(p, off, n)
        r[tag] = dict(mb_s=round(got / MB / max(s, 1e-6), 1), gib=round(got / GiB, 2), s=round(s, 1))
    print(r, flush=True)
    res.append(r)
    json.dump(res, open('/kaggle/working/ioprobe.json', 'w'), indent=1)
# a whole K3 segment, sequential with 16 threads, start to end (what a prefetch before ntl-segrun would cost)
p, CAP = k3[5], 900.0
got, s = par(p, 0, os.path.getsize(p), 16, 64 * MB)
res.append(dict(kind='k3-whole', file=os.path.basename(p), mb_s=round(got / MB / s, 1), gib=round(got / GiB, 2), s=round(s)))
print(res[-1], flush=True)
json.dump(res, open('/kaggle/working/ioprobe.json', 'w'), indent=1)
'''


RUN2 = r'''import glob, json, os, random, subprocess, threading, time
subprocess.run('free -g; df -h /kaggle/temp /kaggle/working /tmp 2>/dev/null; nproc', shell=True)
MB, GiB = 2**20, 2**30
k3 = sorted(glob.glob('/kaggle/input/**/kimik3-q1-seg*-of-23-*.gguf', recursive=True))
res = []


def seq_read(path, chunk=8 * MB, limit=None):
    t, n = time.time(), 0
    with open(path, 'rb', buffering=0) as f:
        while limit is None or n < limit:
            b = f.read(chunk)
            if not b:
                break
            n += len(b)
    return n, time.time() - t


def scattered(path, n_reads=400, chunk=4 * MB, cap=120.0):
    size, t, n = os.path.getsize(path), time.time(), 0
    rng = random.Random(0)
    fd = os.open(path, os.O_RDONLY)
    for _ in range(n_reads):
        if time.time() - t > cap:
            break
        n += len(os.pread(fd, chunk, rng.randrange(0, size - chunk)))
    os.close(fd)
    return n, time.time() - t


def log(**r):
    print(r, flush=True)
    res.append(r)
    json.dump(res, open('/kaggle/working/ioprobe2.json', 'w'), indent=1)


rate = lambda n, s: round(n / MB / max(s, 1e-6), 1)
p = k3[3]
n, s = scattered(p)
log(step='scattered 4 MiB, cold', file=os.path.basename(p), mb_s=rate(n, s), gib=round(n / GiB, 2), s=round(s))
n, s = seq_read(p)
log(step='sequential whole segment, 8 MiB', file=os.path.basename(p), mb_s=rate(n, s), gib=round(n / GiB, 2), s=round(s))
subprocess.run('free -g', shell=True)
n, s = scattered(p, 2000)
log(step='scattered 4 MiB, after the sequential read', mb_s=rate(n, s), gib=round(n / GiB, 2), s=round(s))
n, s = seq_read(p)
log(step='sequential re-read', mb_s=rate(n, s), gib=round(n / GiB, 2), s=round(s))
p = k3[4]
n, s = seq_read(p, 64 * MB, 6 * GiB)
log(step='sequential 64 MiB chunks, 6 GiB', file=os.path.basename(p), mb_s=rate(n, s), s=round(s))
out = {}


def worker(q):
    out[q] = seq_read(q, 8 * MB, 6 * GiB)


t0 = time.time()
ths = [threading.Thread(target=worker, args=(q,)) for q in (k3[6], k3[7])]
[t.start() for t in ths]
[t.join() for t in ths]
tot = sum(v[0] for v in out.values())
log(step='two sequential readers at once, 6 GiB each', mb_s_total=rate(tot, time.time() - t0),
    each=[rate(*v) for v in out.values()], s=round(time.time() - t0))
os.makedirs('/kaggle/temp', exist_ok=True)
buf = os.urandom(64 * MB)
t = time.time()
with open('/kaggle/temp/state.bin', 'wb') as f:
    for _ in range(160):
        f.write(buf)
    f.flush()
    os.fsync(f.fileno())
log(step='local write 10 GiB (/kaggle/temp, fsync)', mb_s=rate(160 * 64 * MB, time.time() - t), s=round(time.time() - t))
subprocess.run('sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true', shell=True)
n, s = seq_read('/kaggle/temp/state.bin', 64 * MB)
log(step='local read 10 GiB', mb_s=rate(n, s), s=round(s))
os.remove('/kaggle/temp/state.bin')
'''


def build():
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {NAME}\n\nRead speed of the Kimi-K3 segments and the GLM-5.3 mirrors from the input mount "
              "(sequential, 16-thread, mmap). CPU, private."},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": RUN2 if V2 else RUN}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": SEGS if V2 else SEGS + GLM, "competition_sources": [], "kernel_sources": [],
            "model_sources": [], "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}")


if __name__ == "__main__":
    build()
