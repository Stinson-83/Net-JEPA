import json

import pandas as pd
import pytest

from netjepa_prep.v2.folds import load_folds, make_folds, save_folds


def _caps():
    rows = []
    for i in range(30):
        app = ['a', 'b', 'web'][i % 3]
        rows.append(dict(capture_key=f's:{app}{i}', source='s', app=app, traffic_class=app,
                         group=f'site{i % 4}' if app == 'web' else f's:{app}{i}'))
    return pd.DataFrame(rows)


def test_folds_are_disjoint_and_keep_groups_whole():
    f = make_folds(_caps(), seed=0)
    tested = [c for fold in f['folds'] for c in fold['test']]
    assert sorted(tested) == f['captures']
    for fold in f['folds']:
        tr, va, te = map(set, (fold['train'], fold['val'], fold['test']))
        assert not (tr & va or tr & te or va & te) and tr | va | te == set(f['captures'])
        assert not {f['groups'][c] for c in tr | va} & {f['groups'][c] for c in te}
        assert not {f['groups'][c] for c in tr} & {f['groups'][c] for c in va}


def test_save_is_once_and_load_checks_the_hash(tmp_path):
    p = tmp_path / 'folds.json'
    save_folds(make_folds(_caps()), p)
    assert load_folds(p)['seed'] == 0
    with pytest.raises(FileExistsError):
        save_folds(make_folds(_caps()), p)
    d = json.loads(p.read_text()); d['folds'][0]['test'].pop()
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_folds(p)


def test_v2_excludes_small_units_and_reports_coverage():
    from netjepa_prep.v2.folds import small_units, unit_coverage
    caps = _caps()
    caps = pd.concat([caps, pd.DataFrame([dict(capture_key='s:tiny0', source='s', app='tiny',
                                               traffic_class='tiny', group='s:tiny0')])], ignore_index=True)
    assert small_units(caps) == ['s|tiny']
    f = make_folds(caps, seed=0, exclude_small=True)
    assert f['excluded'] == ['s:tiny0'] and 's:tiny0' not in f['captures'] and 's:tiny0' in f['groups']
    cov = unit_coverage(f)
    assert set(cov) == {'s|a', 's|b', 's|web'} and all(len(v) == 3 for v in cov.values())
