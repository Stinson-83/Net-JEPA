"""GUARD (read-only): rule 2 — capture-level, frozen 3-fold splits."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ROOT / 'data' / 'folds' / 'folds.json'


@pytest.fixture(scope='module')
def folds():
    from netjepa_prep.v2.folds import load_folds
    assert FOLDS.exists(), 'frozen folds missing: data/folds/folds.json (Stage 0e)'
    return load_folds(FOLDS)


def test_frozen_file_matches_its_hash():
    assert FOLDS.exists(), 'frozen folds missing: data/folds/folds.json (Stage 0e)'
    digest = (FOLDS.parent / 'folds.json.sha256').read_text().split()[0]
    assert hashlib.sha256(FOLDS.read_bytes()).hexdigest() == digest


def test_loader_rejects_a_tampered_file(tmp_path):
    from netjepa_prep.v2.folds import load_folds
    assert FOLDS.exists(), 'frozen folds missing: data/folds/folds.json (Stage 0e)'
    data = json.loads(FOLDS.read_text())
    data['folds'][0]['test'] = data['folds'][0]['test'][1:]
    bad = tmp_path / 'folds.json'
    bad.write_text(json.dumps(data))
    (tmp_path / 'folds.json.sha256').write_text((FOLDS.parent / 'folds.json.sha256').read_text())
    with pytest.raises(ValueError):
        load_folds(bad)


def test_three_folds_disjoint_by_capture_and_group(folds):
    caps = set(folds['captures'])
    groups = folds['groups']
    assert len(folds['folds']) == 3
    tested = []
    for f in folds['folds']:
        tr, va, te = set(f['train']), set(f['val']), set(f['test'])
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te <= caps
        g_tr = {groups[c] for c in tr | va}
        g_te = {groups[c] for c in te}
        assert not (g_tr & g_te), 'a group (capture / web site / game) is split across train and test'
        tested += list(te)
    assert len(tested) == len(set(tested)), 'a capture is tested in more than one fold'
    assert set(tested) == caps, 'every capture is tested exactly once'
