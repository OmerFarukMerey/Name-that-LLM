# Last step of Roman Tamrazov's public notebook "Name That LLM | Who am I 2?" (kaggle.com/code/romantamrazov/name-that-llm-who-am-i-2,
# version of 2026-12-24), unchanged: passages of one prompt group with the same label get different labels of that family when
# it is cheap and they share wording. infer.py saves the groups for it.
try:
    if not FAST_COMMIT:
        import numpy as np, pandas as pd, os
        from scipy.special import softmax
        from pathlib import Path
        _old = validate_submission(OUT)
        _names = list(labels)
        _y = pd.Index(_names).get_indexer(_old.model)
        _base = pd.Index(_names).get_indexer(base_predictions.model)
        _z = np.asarray(refined_lp, dtype=float).copy()
        assert _z.shape == (len(_old), 18) and np.isfinite(_z).all()
        _p = softmax(_z, axis=1)
        _eligible = (_y == _base) & (_y == _p.argmax(1))
        _family = np.array([s.split('-')[0] for s in _names])
        _new = _y.copy()
        # Revisit duplicate authors only in semantic groups with lexical corroboration.
        from scipy.optimize import linear_sum_assignment
        from sklearn.feature_extraction.text import TfidfVectorizer
        _gfile = Path('/kaggle/temp/whoami_groups.npz')
        if _gfile.exists():
            with np.load(_gfile, allow_pickle=False) as _g:
                assert _g['ids'].tolist() == _old.id.astype(str).tolist()
                _groups = _g['groups']
            _texts = query_df.text.fillna('').astype(str).tolist()
            _X = TfidfVectorizer(stop_words='english', ngram_range=(1,2), sublinear_tf=True).fit_transform(_texts)
            _proposals = []
            for _gid in np.unique(_groups):
                _ix = np.flatnonzero(_groups == _gid)
                if not 2 <= len(_ix) <= 18: continue
                _sim = (_X[_ix] @ _X[_ix].T).toarray()
                for _fam in ('gpt','claude','gemini','glm'):
                    _j = np.flatnonzero(_family[_y[_ix]] == _fam)
                    _cols = np.flatnonzero(_family == _fam)
                    if not 2 <= len(_j) <= len(_cols): continue
                    _rows = _ix[_j]
                    if len(np.unique(_y[_rows])) == len(_rows): continue
                    _s = _sim[np.ix_(_j,_j)]
                    np.fill_diagonal(_s, 0.)
                    if np.min(_s.max(1)) < .16: continue
                    _cost = _z[np.ix_(_rows,_cols)].copy()
                    _allowed = (_z[_rows,_y[_rows]][:,None] - _cost <= .85)
                    _allowed &= _eligible[_rows,None] | (_cols[None,:] == _y[_rows,None])
                    _rr,_cc = linear_sum_assignment(np.where(_allowed,-_cost,1e6))
                    if not _allowed[_rr,_cc].all(): continue
                    _pred = _cols[_cc]; _changed = _pred != _y[_rows]
                    if not _changed.any(): continue
                    _loss = (_z[_rows,_y[_rows]] - _z[_rows,_pred]).sum()
                    if _loss > .55: continue
                    _proposals.append((_loss,_rows[_changed],_pred[_changed]))
            _budget = max(1,int(.025*len(_y)))
            for _,_rows,_pred in sorted(_proposals,key=lambda x:x[0]):
                if len(_rows)>_budget: continue
                _new[_rows] = _pred; _budget -= len(_rows)
        # Preserve the baseline on typography conflicts and validate atomically.
        for _i in np.flatnonzero(_new != _y):
            _t = str(query_df.text.iloc[_i]); _l = _names[_new[_i]]
            if ((' — ' in _t and _l not in {'claude-opus-4-6','claude-opus-5','glm-5.3','glm-5.3-flash'}) or
                (any(c in _t for c in '’‘“”') and _l.startswith(('claude-','glm-'))) or
                ('—' in _t and _l.startswith('gemini-'))):
                _new[_i] = _y[_i]
        _candidate = _old.copy(); _candidate['model'] = np.asarray(_names)[_new]
        _tmp = Path(OUT).with_suffix('.whoami.parquet')
        _candidate.to_parquet(_tmp,index=False)
        assert validate_submission(_tmp).equals(_candidate)
        os.replace(_tmp,OUT)
        print('Additional revisions:', int((_new != _y).sum()), flush=True)
except Exception as exc:
    print("Optional revision skipped:", repr(exc), flush=True)
