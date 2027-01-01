"""Merge warm_score.py shards into one npz and check completeness.

usage: merge_warm.py --prefix <out prefix used by warm_score.py> --shards n --ids ids.npy --state state.pt
                     [--questions A] [--keep-warm] [--out merged.npz]
Checks: all n shards present; same state hash, direction hash and ids file in every shard; every id to be scored
(ids file minus the state's warm-set corpus ids, unless --keep-warm) appears exactly once; all scores finite.
Output (default <prefix>[.<questions>].npz): ids (in ids-file order), scores [n,16], names, n_targets, state, directions.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import load_state, atomic_save_npz
from warm_score import ids_to_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True); ap.add_argument('--shards', type=int, required=True)
    ap.add_argument('--ids', required=True); ap.add_argument('--state', required=True)
    ap.add_argument('--questions', default=None, help='set if warm_score.py was run with several question sets')
    ap.add_argument('--keep-warm', action='store_true'); ap.add_argument('--out', default=None)
    ap.add_argument('--warm-hash', default=None, help='assert the state warm ids sha256 starts with this')
    a = ap.parse_args()
    st = load_state(a.state, a.warm_hash)
    want = ids_to_score(np.load(os.path.expanduser(a.ids)), st, a.keep_warm)
    assert len(np.unique(want)) == len(want), 'duplicate ids in the ids file'
    pos = {int(i): j for j, i in enumerate(want)}
    tag = '' if a.questions is None else '.' + a.questions
    S = np.full((len(want), 16), np.nan); n = np.zeros(len(want), np.int64); cnt = np.zeros(len(want), np.int64)
    names = dirs = None
    for s in range(a.shards):
        p = '%s%s.shard%dof%d.npz' % (a.prefix, tag, s, a.shards)
        assert os.path.exists(p), 'missing shard ' + p
        z = np.load(p)
        assert str(z['state']) == st['hash'], ('state mismatch', p)
        assert bool(z['keep_warm']) == a.keep_warm and int(z['shards']) == a.shards and int(z['shard']) == s
        dirs = str(z['directions']) if dirs is None else dirs
        assert str(z['directions']) == dirs, ('direction mismatch', p)
        names = list(z['names']) if names is None else names
        assert list(z['names']) == names
        assert np.array_equal(z['ids'], want[s::a.shards]), ('shard ids differ from ids[%d::%d]' % (s, a.shards), p)
        j = np.array([pos[int(i)] for i in z['ids']], dtype=np.int64)
        np.add.at(cnt, j, 1); S[j] = z['scores']; n[j] = z['n_targets']
    assert (cnt == 1).all(), 'ids not scored exactly once: %d missing, %d repeated' % ((cnt == 0).sum(), (cnt > 1).sum())
    assert np.isfinite(S).all() and (n > 0).all()
    out = a.out or '%s%s.npz' % (a.prefix, tag)
    atomic_save_npz(out, ids=want, scores=S, names=np.array(names), n_targets=n, state=st['hash'], directions=dirs)
    print('merged', out, S.shape, 'tokens', int(n.sum()), 'state', st['hash'][:16], 'directions', dirs)


if __name__ == '__main__':
    main()
