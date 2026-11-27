"""ntl-k3bin: build the Kimi-K3 ntl-segrun (exp076) in a private CPU session with internet, on the docker image of the
public 0.720 (ranjeet258's Sibling Odds V1), so no GPU quota is spent and the binary matches the image it will run on.

Recipe = teddybrown414's kimi_score_kernel.py section 1 (the build behind kimi-k3-likelihood-name-that-llm, whose train
scores exp076's head is fitted on): unsloth's llama.cpp fork (branch dsv41-mxfp8-pin, needed for IQ1_XXXS) + xerneas'
ntl-kimi-k3-segrun.patch (from kimik3-q1-ntl-segs-a) + his NTL_OT1 tensor-override option, CUDA arch 75 (T4), static
ggml, cudart / cublas / cublasLt copied next to the binary. The branch is pinned to its newest commit before
2026-11-23 (his run built on 11-22); the patch goes on the newest of its 80 ancestors it applies to cleanly, else with
fuzz 3 on the pin (as his build did). Output: /kaggle/working/ntl-bin + build.json.

    python kaggle/glmll/build_k3bin.py          # writes kaggle/glmll/ntl-k3bin/
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
SEGS_A = "xerneas/kimik3-q1-ntl-segs-a"
NAME = "ntl-k3bin"

BUILD = r'''import glob, hashlib, json, os, re, shutil, subprocess, time
from pathlib import Path

T0 = time.time()
OUT = Path('/kaggle/working/ntl-bin'); (OUT / 'lib').mkdir(parents=True, exist_ok=True)
REP = {}


def save():
    REP['elapsed_s'] = round(time.time() - T0)
    Path('/kaggle/working/build.json').write_text(json.dumps(REP, indent=1))


def sh(cmd, check=True, env=None):
    print('$', cmd if isinstance(cmd, str) else ' '.join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, errors='replace', env=env)
    tail = '\n'.join((r.stdout + r.stderr).splitlines()[-30:])
    if tail:
        print(tail, flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f'rc={r.returncode}')
    return r


sh('nvidia-smi -L; which nvcc; ls -d /usr/local/cuda*; nvcc --version; cmake --version | head -1; nproc; free -g; '
   'df -h /kaggle/temp /kaggle/working', check=False)
patch = sorted(glob.glob('/kaggle/input/**/ntl-kimi-k3-segrun.patch', recursive=True))[0]
REP['patch_sha256'] = hashlib.sha256(Path(patch).read_bytes()).hexdigest()
SRC = Path('/kaggle/temp/lcpp')
sh(['git', 'clone', '-q', '--branch', 'dsv41-mxfp8-pin', '--shallow-since=2026-10-15',
    'https://github.com/unslothai/llama.cpp', str(SRC)])
pin = sh(['git', '-C', str(SRC), 'rev-list', '-1', '--before=2026-11-23T00:00:00Z', 'HEAD']).stdout.strip()
REP['branch_head'] = sh(['git', '-C', str(SRC), 'log', '-1', '--format=%H %cI', 'HEAD']).stdout.strip()
REP['pin'] = sh(['git', '-C', str(SRC), 'log', '-1', '--format=%H %cI %s', pin]).stdout.strip()
revs = sh(['git', '-C', str(SRC), 'rev-list', '--max-count=80', pin]).stdout.split()
base = None
for rev in revs:
    subprocess.run(['git', '-C', str(SRC), 'checkout', '-q', '--force', rev], check=True)
    if subprocess.run(['git', '-C', str(SRC), 'apply', '--check', patch], capture_output=True).returncode == 0:
        base = rev
        break
if base:
    sh(['git', '-C', str(SRC), 'apply', patch])
    REP['patch'] = {'clean_on': base, 'commits_back': revs.index(base)}
else:
    subprocess.run(['git', '-C', str(SRC), 'checkout', '-q', '--force', pin], check=True)
    sh(f'cd {SRC} && patch -p1 --fuzz=3 < {patch}')
    REP['patch'] = 'fuzz 3 on the pin'
save()
# teddybrown414's NTL_OT1 option: tensors matching the regex go to the second GPU (the last segment's split)
cpp = SRC / 'tools/ntl-segrun/ntl-segrun.cpp'
c = cpp.read_text()
edits = [
    ('    int ubatch_div = 1;\n};', '    int ubatch_div = 1;\n    std::string ot1;\n};'),
    ('        else if (k == "--ubatch-div")      a.ubatch_div = atoi(val().c_str());\n',
     '        else if (k == "--ubatch-div")      a.ubatch_div = atoi(val().c_str());\n'
     '        else if (k == "--ot1")             a.ot1 = val();\n'),
    ('    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);\n    if (!model) {\n        die("cannot load model");',
     '    static std::vector<llama_model_tensor_buft_override> ot;\n'
     '    std::string ot1 = a.ot1;\n'
     '    if (ot1.empty() && getenv("NTL_OT1")) {\n'
     '        ot1 = getenv("NTL_OT1");\n'
     '    }\n'
     '    static std::string ot1_keep;\n'
     '    if (!ot1.empty()) {\n'
     '        ggml_backend_dev_t dev1 = nullptr;\n'
     '        int n_gpu = 0;\n'
     '        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {\n'
     '            ggml_backend_dev_t d = ggml_backend_dev_get(i);\n'
     '            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && n_gpu++ == 1) {\n'
     '                dev1 = d;\n'
     '            }\n'
     '        }\n'
     '        if (!dev1) {\n'
     '            die("--ot1: no second GPU");\n'
     '        }\n'
     '        ot1_keep = ot1;\n'
     '        ot.push_back({ot1_keep.c_str(), ggml_backend_dev_buffer_type(dev1)});\n'
     '        ot.push_back({nullptr, nullptr});\n'
     '        mp.tensor_buft_overrides = ot.data();\n'
     '        fprintf(stderr, "ntl-segrun: --ot1 %zu chars -> %s\\n", ot1_keep.size(), ggml_backend_dev_name(dev1));\n'
     '    }\n'
     '    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);\n    if (!model) {\n        die("cannot load model");'),
]
for a_, b_ in edits:
    assert c.count(a_) == 1, ('segrun edit anchor', a_[:60], c.count(a_))
    c = c.replace(a_, b_)
cpp.write_text(c)
nvcc = shutil.which('nvcc') or sorted(glob.glob('/usr/local/cuda*/bin/nvcc'))[-1]
cuda_root = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
env = dict(os.environ, CUDACXX=nvcc, PATH=os.path.dirname(nvcc) + ':' + os.environ['PATH'])
stubs = (glob.glob(f'{cuda_root}/lib64/stubs/libcuda.so') + glob.glob(f'{cuda_root}/targets/*/lib/stubs/libcuda.so')
         + glob.glob('/usr/local/cuda*/lib64/stubs/libcuda.so') + glob.glob('/usr/local/cuda*/targets/*/lib/stubs/libcuda.so'))
assert stubs, 'no libcuda stub'
REP['cuda'] = {'nvcc': nvcc, 'root': cuda_root, 'stub': stubs[0],
               'version': sh([nvcc, '--version']).stdout.strip().splitlines()[-1]}
save()
t = time.time()
sh(['cmake', '-S', str(SRC), '-B', str(SRC / 'build'), '-DGGML_CUDA=ON', '-DCMAKE_CUDA_ARCHITECTURES=75',
    '-DBUILD_SHARED_LIBS=OFF', '-DGGML_NATIVE=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DCMAKE_BUILD_TYPE=Release',
    f'-DCUDAToolkit_ROOT={cuda_root}', f'-DCUDA_cuda_driver_LIBRARY={stubs[0]}'], env=env)
sh(['cmake', '--build', str(SRC / 'build'), '--target', 'ntl-segrun', '-j', str(os.cpu_count() or 4)], env=env)
REP['build_s'] = round(time.time() - t)
exe = next(Path(p) for p in glob.glob(str(SRC / 'build/**/ntl-segrun'), recursive=True) if os.access(p, os.X_OK))
shutil.copy2(exe, OUT / 'ntl-segrun')
for line in sh(['ldd', str(exe)], check=False).stdout.splitlines():
    m = re.search(r'(\S*(cudart|cublas|cublasLt)\S*\.so\S*) => (\S+)', line)
    if m:
        shutil.copy2(os.path.realpath(m.group(3)), OUT / 'lib' / m.group(1))
REP['ldd'] = sh(['ldd', str(OUT / 'ntl-segrun')], check=False).stdout.splitlines()
REP['files'] = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(OUT.rglob('*')) if p.is_file()}
save()
print(json.dumps(REP, indent=1), flush=True)
'''


def build():
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {NAME}\n\nKimi-K3 ntl-segrun built for T4 (unsloth llama.cpp dsv41-mxfp8-pin + xerneas' patch + "
              "teddybrown414's NTL_OT1 option), CPU session with internet, on the public 0.720's docker image. Private."},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": BUILD}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [SEGS_A], "competition_sources": [],
            "kernel_sources": [], "model_sources": [], "docker_image": DOCKER, "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}: {len(cells)} cells")


if __name__ == "__main__":
    build()
