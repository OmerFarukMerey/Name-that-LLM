"""A TPU notebook that fetches its training code when it starts, not when it is pushed.

A TPU session waits 17-34 h in the queue and only one may wait, so whatever is wrong or missing in the recipe at the push stays.
Here the notebook is only a launcher: at its start it downloads the newest version of the private dataset ntl-tpu-code (kagglehub with
the session's own token) and runs its main.py. Should the download or that code fail, the copy inside the notebook runs.

    python kaggle/bicluster/build_tpu_launch.py code '<jobs>'              -> ntl-tpu-code/ (upload: kaggle datasets create / version)
    python kaggle/bicluster/build_tpu_launch.py launch <name> [--dry]      -> the launcher notebook, private
    python kaggle/bicluster/build_tpu_launch.py upload dev|live "<note>"   -> a new version of ntl-tpu-code-dev / ntl-tpu-code

A dry launcher reads ntl-tpu-code-dev: new code is rehearsed there on a CPU session before it goes live, because whatever is live
when the queued TPU session starts will run.

<jobs>: [["q38c", {"share": 1.0, ...}], ...] = tags of build_tpu_reader.BASES with settings that differ from ARGS; for a dry launcher
(CPU session, tiny model, real data) main.py takes jobs_dry.json, the same jobs with the rehearsal's sizes.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
import build_tpu_reader as B  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE / "ntl-tpu-code"
OWNER = "omerfarukmerey"
FILES = ["tpu_cluster.py", "tpu_hybrid.py", "tpu_run.py", "pool_keys.py"]
DATA = ["more_rows.parquet", "official_folds.json", "style.npz", "eval_refs.npz", "near_official.npy"]        # build_tpu_data.py
DRY = dict(cpu_test=True, deadline_s=8500, rows=2, stage2_passes=0.1, max_passes=0.002, eval_at=[0.5], init_fresh_min=0, least_s=600, close_passages=400, fold_gap=-1)
# exp141: what the cluster readers get for a session with labelled answers in their clusters
SHOWN = dict(show_p=0.5, show_min=0.15, show_most=4, eval_refs="eval_refs.npz", shown_sets=dict(mid=["fresh"], stage1=["fresh"], close=["fresh"], final=["fresh", "stack"], soup=["fresh", "stack"]),
             sets=dict(init=["fresh", "exam", "stack"], mid=["fresh"], stage1=["fresh"], close=["fresh"], final=["fresh", "exam", "pairs", "stack"], soup=["fresh", "exam", "stack"]), eval_at=[0.5],
             # about half a pass of new passages each: a little more per step than ARGS has for three passes; `soup`, the average with the published weights, is exported too
             lr=5e-5, head_lr=1.5e-4, close_lr=3e-5, close_head_lr=1e-4, lr2=1.5e-5, head_lr2=6e-5)
SESSIONS = {"a": [["q38c", dict(share=1.0, eval_at=[0.5])], ["qwen32", dict(share=0.001, eval_at=[0.5])]],
            "b": [["mistral", dict(SHOWN, share=1.0)], ["gemma", dict(SHOWN, share=1.25)], ["qwen32", dict(SHOWN, share=1.3)], ["phi4", dict(SHOWN, share=0.7)]],
            # fast: the two readers that read 900 tokens per second on two T4s (the large ones 250 to 500, and are no better alone), half a session each:
            # labelled answers multiply the tokens to read, and every reader gains with the share of the pool it has seen (exp150); Mistral only if both fail
            "on": [["q38d", dict(share=1.0, eval_at=[0.5])], ["phi4", dict(SHOWN, share=0.001)]],
            "fast": [["phi4", dict(SHOWN, share=1.0)], ["q14", dict(SHOWN, share=1.0)], ["mistral", dict(SHOWN, share=0.001)]]}
# every reader the launcher may be asked for: its checkpoint and its base are attached
TAGS = ["q38", "q38a", "q38c", "phi4", "q14", "mistral", "qwen32", "olmo", "gemma"]

END = '''# the launcher runs its own copy when nothing was trained here
trained = [j[0] for j in JOBS if any(os.path.isdir(f"/kaggle/working/{j[0]}/{t}") for t in ("stage1", "final"))]
say("trained:", trained)
sys.exit(0 if trained else 5)
'''

LAUNCH = r'''import json, os, re, shutil, subprocess, sys, time
T0 = time.time()
EMBEDDED, src = "/kaggle/temp/embedded", None
# a batch session may not attach a dataset, but its own token may download one through the public API
FETCH = "import os, sys; os.environ['DISABLE_KAGGLE_CACHE'] = 'true'; import kagglehub; print('AT', kagglehub.dataset_download('__OWNER__/__CODE__' + sys.argv[1], force_download=True))"
older = ""
for k in range(9):
    r = subprocess.run([sys.executable, "-c", FETCH, older], capture_output=True, text=True)
    m = re.search(r"^AT (.+)$", r.stdout, re.M)
    if m and os.path.isfile(m.group(1) + "/main.py"):
        src = m.group(1)
        break
    print("fetch", k, r.returncode, older, (r.stderr or r.stdout)[-400:], flush=True)
    v = re.search(r"/versions/(\d+)", r.stderr or "")
    if k >= 5 and v and int(v.group(1)) > 1:               # a version that was uploaded minutes ago is not served yet: the one before it is
        older = f"/versions/{int(v.group(1)) - 1}"
    if k in (0, 3):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kagglehub"])
    time.sleep(0 if older else 10 * (k + 1))
env = dict(os.environ, NTL_T0=str(T0), NTL_DRY="__DRY__")
for folder in [f for f in (src, EMBEDDED) if f]:
    print("== running", folder, json.load(open(folder + "/stamp.json")), f"after {time.time() - T0:.0f} s", flush=True)
    for f in os.listdir(folder):
        if os.path.isfile(os.path.join(folder, f)):
            shutil.copy(os.path.join(folder, f), "/kaggle/working/" + f)
    code = subprocess.run([sys.executable, "-u", "main.py"], cwd="/kaggle/working", env=env).returncode
    print("== exit", code, f"after {time.time() - T0:.0f} s", flush=True)
    if code == 0 or time.time() - T0 > 3 * 3600:        # a failure within three hours leaves room for the copy inside the notebook
        break
'''


def sources():
    data = {B.BASES[t][0] for t in TAGS} | {B.BASES[t][2][8:] for t in TAGS if B.BASES[t][2].startswith("dataset:")}
    data |= {"oporstone/ntl-clean-pool-v1", B.ADISAK, B.BARNEY, "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"}
    return sorted(data), sorted({B.BASES[t][2] for t in TAGS if not B.BASES[t][2].startswith("dataset:")})


def build_code(jobs):
    def rows(extra):
        out = []
        for tag, own in jobs:
            d, ckpt, _, piece, least, base = B.BASES[tag]
            a = {**B.ARGS, "init_fresh_min": least, **base, **own, **extra}
            if extra and len(jobs) > 2:                     # several readers in one rehearsal: a CPU reads the judged sets so slowly that no time is left to train
                few = {k: ["fresh"] for k in ("init", "mid", "stage1", "close", "soup")}
                a.update(sets=dict(few, final=["fresh", "pairs"]), shown_sets=dict(final=["fresh"]) if a.get("show_p") else {})
            out.append([tag, d, ckpt, piece, a])
        return out

    CODE.mkdir(exist_ok=True)
    for f in FILES:
        (CODE / f).write_bytes((HERE / f).read_bytes())
    run = B.RUN.replace("JOBS = json.loads('__JOBS__')", "JOBS = json.load(open('jobs_dry.json' if os.environ.get('NTL_DRY') == '1' else 'jobs.json'))")
    run = run.replace("T0 = time.time()\n", "T0 = float(os.environ.get('NTL_T0') or time.time())\n", 1)
    run = run.replace("__PINS__", repr(B.PINS)).replace("__ADISAK__", B.ADISAK).replace("__BARNEY__", B.BARNEY)
    assert "NTL_DRY" in run and "NTL_T0" in run and "__" not in run.replace("__init__", "").replace("__name__", "").replace("__version__", "")
    main = "\n\n".join([B.FRESH.replace("__SEED__", str(B.SEED)), B.PAIRS, run, END])
    compile(main, "main.py", "exec")
    (CODE / "main.py").write_text(main, encoding="utf-8")
    (CODE / "jobs.json").write_text(json.dumps(rows({}), indent=1), encoding="utf-8")
    (CODE / "jobs_dry.json").write_text(json.dumps(rows({**DRY, "deadline_s": max(DRY["deadline_s"], 3000 * len(jobs))}), indent=1), encoding="utf-8")
    now = subprocess.run(["date", "-u", "+%Y-%m-%d %H:%M UTC"], capture_output=True, text=True).stdout.strip()
    missing = [f for f in DATA if not (CODE / f).is_file()]
    assert not missing, missing
    (CODE / "stamp.json").write_text(json.dumps(dict(built=now, jobs=[[t, o] for t, o in jobs])), encoding="utf-8")
    (CODE / "dataset-metadata.json").write_text(json.dumps(dict(title="ntl-tpu-code", id=f"{OWNER}/ntl-tpu-code", licenses=[dict(name="other")]), indent=1), encoding="utf-8")
    print("code:", sorted(p.name for p in CODE.iterdir()), (CODE / "stamp.json").read_text())


def build_launcher(name, dry, earlier=()):
    """earlier: our own sessions whose output is attached, so that the code may go on from their checkpoints."""
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(CODE.iterdir()) if p.suffix in (".py", ".json") and p.name != "dataset-metadata.json"}
    embed = "import json, os\nos.makedirs('/kaggle/temp/embedded', exist_ok=True)\nfor name, text in json.loads(r'''" + json.dumps(files).replace("'", "\\u0027") \
        + "''').items():\n    open('/kaggle/temp/embedded/' + name, 'w', encoding='utf-8').write(text)\n"
    space = {}
    exec(compile(embed.replace("/kaggle/temp/embedded", str(HERE / name / "check")), "embed", "exec"), space)      # the copy survives the trip
    for f, t in files.items():
        p = HERE / name / "check" / f
        assert p.read_text(encoding="utf-8") == t, f
        p.unlink()
    (HERE / name / "check").rmdir()
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp106 / exp132: trains authorship readers on a TPU v5e-8; the code is fetched at the start. Private."},
             code(embed), code(LAUNCH.replace("__OWNER__", OWNER).replace("__CODE__", "ntl-tpu-code-dev" if dry else "ntl-tpu-code").replace("__DRY__", "1" if dry else "0"))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    data, models = sources()
    meta = {"id": f"{OWNER}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": not dry, "enable_internet": True, "keywords": [], "dataset_sources": data,
            "kernel_sources": [B.SOURCE, "omerfarukmerey/ntl-pool-near", "omerfarukmerey/ntl-extra-prep", *(f"{OWNER}/{k}" for k in earlier)], "competition_sources": ["name-that-llm"], "model_sources": models}
    if not dry:
        meta["machine_shape"] = "TpuV5E8"
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("launcher", name, "dry" if dry else "TPU", len(data), "datasets", len(models), "models;", json.loads(files["stamp.json"]))


def upload(where, note, tries=5, patience=200):
    """A new version of the private code dataset; the folder is copied so that its metadata can name the target. Done only when the
    archive, which is what a launcher downloads, is served and holds these very files: twice on 12-25 a version was listed as ready, its
    files too, but its archive stayed a 404 for good. Good versions are served after 30 to 130 seconds; after `patience` the files go up
    again as the next version."""
    import shutil
    import tempfile
    import time
    import zipfile

    name = {"dev": "ntl-tpu-code-dev", "live": "ntl-tpu-code"}[where]
    tools = HERE.parents[0] / "tools"

    def kgl(*a):
        try:
            return subprocess.run([sys.executable, "kgl.py", "datasets", *a], cwd=tools, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(a, 1, "", "Error: no answer")

    want = {f.name: f.read_bytes() for f in CODE.iterdir() if f.name != "dataset-metadata.json"}
    for attempt in range(tries):
        with tempfile.TemporaryDirectory() as t:
            for f in CODE.iterdir():
                shutil.copy(f, t)
            (Path(t) / "dataset-metadata.json").write_text(json.dumps(dict(title=name, id=f"{OWNER}/{name}", licenses=[dict(name="other")])), encoding="utf-8")
            there = "ready" in kgl("status", f"{OWNER}/{name}").stdout
            r = kgl("version", "-p", t, "-m", note) if there else kgl("create", "-p", t)
            print(where, name, "new version" if there else "created (private)", ((r.stdout + r.stderr).strip().splitlines() or ["no answer"])[-1][:200], flush=True)
        t0 = time.time()
        while time.time() - t0 < patience:
            time.sleep(20)
            with tempfile.TemporaryDirectory() as t:
                r = kgl("download", f"{OWNER}/{name}", "-p", t)
                z = Path(t) / f"{name}.zip"
                if not z.is_file():
                    continue
                with zipfile.ZipFile(z) as a:
                    got = {i: a.read(i) for i in a.namelist()}
            wrong = sorted(k for k in want if got.get(k) != want[k]) + sorted(set(got) - set(want))
            print(f"  {time.time() - t0:.0f} s: archive served, {len(got)} files,", "ALL EQUAL to the local folder" if not wrong else f"DIFFERENT: {wrong}", flush=True)
            if not wrong:
                return True
        print(f"  the archive of this version is not served after {patience} s: once more", flush=True)
    print("  THE ARCHIVE IS NOT SERVED", flush=True)
    return False


if __name__ == "__main__":
    if sys.argv[1] == "code":
        build_code(SESSIONS.get(sys.argv[2]) or json.loads(sys.argv[2]))
    elif sys.argv[1] == "upload":
        sys.exit(0 if upload(sys.argv[2], sys.argv[3]) else 1)
    else:
        (HERE / sys.argv[2] / "check").mkdir(parents=True, exist_ok=True)
        build_launcher(sys.argv[2], "--dry" in sys.argv, sys.argv[sys.argv.index("--after") + 1].split(",") if "--after" in sys.argv else ())
