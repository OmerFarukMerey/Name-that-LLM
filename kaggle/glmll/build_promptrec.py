"""exp087 step 1: reconstruct the user request behind every train passage, for a GLM likelihood read after that request
(prefix R) instead of the 0.716's length-only user turn (prefix B). The competition's prompts are topic + style
requests ("a lyrical paragraph about the Voyager Golden Record"); prefix B tells GLM only the length, so the opening
tokens of every text are scored blind. Under the request a GLM text's opening should become much more likely to its
own model than other models' texts do.

Qwen3-8B (the instruct model attached to the public pipeline as qwen-lm/qwen-3/Transformers/8b/1, so the same
reconstruction can run at test time), thinking off, greedy, one passage at a time as in the test (no prompt groups).

    python kaggle/glmll/build_promptrec.py          # writes kaggle/glmll/ntl-promptrec/
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
MODELS = ["qwen-lm/qwen-3/Transformers/8b/1"]
NAME = "ntl-promptrec"

ASK = ("Here is a single paragraph that an AI assistant wrote in reply to a user's request.\n\n"
       "Paragraph:\n\"\"\"{text}\"\"\"\n\n"
       "What did the user most likely ask for? Reply with the user's request only, as one sentence that starts with "
       "a verb such as \"Write\", \"Describe\" or \"Explain\" and names the topic and the tone or style of the "
       "paragraph. Do not mention a word count or the paragraph format.")

PROMPTREC = '''import re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ASK = {ask!r}
MAX_NEW = 48


def clean(s):
    s = s.strip().split("\\n")[0].strip().strip('"').strip()
    s = re.sub(r"\\s+", " ", s)
    return s if s.endswith((".", "!", "?")) else s + "."


def reconstruct(path, texts, batch=16):
    """One request per text: greedy, thinking off, left padding, longest texts first."""
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map="auto").eval()
    msgs = [tok.apply_chat_template([{{"role": "user", "content": ASK.format(text=t)}}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for t in texts]
    enc = [tok(m, add_special_tokens=False).input_ids for m in msgs]
    order = np.argsort([-len(e) for e in enc], kind="stable")
    dev = model.get_input_embeddings().weight.device
    out = [None] * len(texts)
    with torch.no_grad():
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            L = max(len(enc[i]) for i in idx)
            x = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, L - len(enc[i]):] = torch.tensor(enc[i])
                att[r, L - len(enc[i]):] = 1
            g = model.generate(input_ids=x.to(dev), attention_mask=att.to(dev), max_new_tokens=MAX_NEW,
                               do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id)
            for r, i in enumerate(idx):
                out[i] = clean(tok.decode(g[r, L:], skip_special_tokens=True))
        # a padded row whose attention broke decodes to "!!!..." (token 0): redo those one at a time, unpadded
        bad = [i for i, s in enumerate(out) if not re.sub(r"[!.\\s]", "", s)]
        for i in bad:
            xi = torch.tensor([enc[i]]).to(dev)
            g = model.generate(input_ids=xi, attention_mask=torch.ones_like(xi), max_new_tokens=MAX_NEW, do_sample=False,
                               temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            out[i] = clean(tok.decode(g[0, len(enc[i]):], skip_special_tokens=True))
        print(f"redone unpadded: {{len(bad)}}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out
'''

RUN = '''import glob, json, os, subprocess, time
import pandas as pd
exec(open('/tmp/promptrec.py').read())
subprocess.run('nvidia-smi -L', shell=True)
TRAIN = next(p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'name-that-llm' in p)
df = pd.read_csv(TRAIN)
ids, texts = df.id.astype(str).tolist(), df.text.fillna('').astype(str).tolist()
path = os.path.dirname(sorted(glob.glob('/kaggle/input/**/qwen-3/**/8b/**/config.json', recursive=True)
                              + glob.glob('/kaggle/input/**/8b/1/config.json', recursive=True))[0])
t = time.time()
rec = reconstruct(path, texts)
os.makedirs('/kaggle/working/out', exist_ok=True)
json.dump(dict(zip(ids, rec)), open('/kaggle/working/out/promptrec.json', 'w'), ensure_ascii=False, indent=0)
print(f'{len(rec)} requests from {path} in {time.time() - t:.0f} s; empty {sum(not r.strip(".") for r in rec)}',
      flush=True)
for i in range(0, len(ids), 300):
    print(df.model[i], '|', rec[i], '|', texts[i][:120], flush=True)
'''


def build():
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {NAME}\n\nThe most likely user request behind every train passage, reconstructed by Qwen3-8B from "
              "the passage alone (thinking off, greedy): the user turn of a request-conditioned GLM likelihood."},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": "%%writefile /tmp/promptrec.py\n" + PROMPTREC.format(ask=ASK)},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": RUN}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [], "competition_sources": ["name-that-llm"],
            "kernel_sources": [], "model_sources": MODELS, "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4",
            "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}: {len(cells)} cells")


if __name__ == "__main__":
    build()
