"""The prompt group of every passage of oporstone/ntl-clean-pool-v1, for the trainer (tpu_run.py) and the search for near-twin
prompts (build_near.py)."""
import re

import numpy as np
import pandas as pd

norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()


def prompt_keys(pool, regroup, log=print):
    """The canonical prompt, else the source's own group when it is one prompt and not a whole file ("S:" + row: none).

    regroup: {source: file}: two sources whose prompt ids the pool lost, joined back from their original files by text."""
    key = np.where(pool.prompt_canon.fillna("") != "", "C:" + pool.prompt_canon.fillna(""), "G:" + pool.prompt_group.fillna("").astype(str)).astype(object)
    for j, (source, path) in enumerate(regroup.items()):
        rows = np.flatnonzero((pool.source_dataset == source).to_numpy())
        d = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        m = dict(zip(d.text.map(norm), d.prompt_id.astype(str)))
        ids = pool.text.iloc[rows].map(norm).map(m)
        ok = ids.notna().to_numpy()
        key[rows[ok]] = [f"R{j}:{v}" for v in ids[ok]]
        log(f"{source}: {ok.mean():.3f} of {len(rows)} passages joined to {ids.nunique()} prompts")
    key = key.astype(str)
    size = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
    single = (size > 300) | (key == "G:")
    return np.where(single, np.char.add("S:", np.arange(len(pool)).astype(str)), key), single
