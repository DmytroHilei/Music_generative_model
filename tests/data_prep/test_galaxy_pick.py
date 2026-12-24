import numpy as np

from data_prep.retrain_dataset.galaxy_pick import genre_weights, piano_target, singletons, weighted_order


def test_piano_target_solves_share():
    X = piano_target(30.0, 100.0, 0.4)
    assert abs((30 + X) / (100 + X) - 0.4) < 1e-9
    assert piano_target(50.0, 100.0, 0.4) == 0.0


def test_genre_weights_relative_to_classical_and_capped():
    classes = ['classical', 'pop', 'jazz', 'blues']
    r = genre_weights(np.array([64.0, 16.0, 4.0, 0.0]), classes, cap=3.0)
    assert r[0] == 1.0
    assert abs(r[1] - 2.0) < 1e-9
    assert r[2] == 3.0 and r[3] == 3.0          # 4.0 capped, absent genre gets the cap


def test_weighted_order_prefers_heavy_and_never_zero_first():
    w = np.array([0.0, 1.0, 100.0, 1.0])
    firsts = [weighted_order(w, s)[0] for s in range(200)]
    assert 0 not in firsts
    assert np.mean(np.array(firsts) == 2) > 0.9
    assert weighted_order(w, 0)[-1] == 0


def test_singletons_excludes_both_ends_of_a_link():
    ref = np.array([-1, -1, 1, -1, 3])
    est = np.array([0, 0, 0.7, 0, 0.3], np.float32)
    pref = np.array([-1, -1, -1, 0, -1])
    pest = np.array([0, 0, 0, 0.9, 0], np.float32)
    ok = singletons([(ref, est), (pref, pest)], 0.5)
    assert ok.tolist() == [False, False, False, False, True]


def test_genre_table_unknown_for_short_and_unlabelled():
    from data_prep.labels.pseudo.genre_table import table
    notes = np.array([10, 100, 200, 300])
    pos = np.array([0, 1, 3])
    prob = np.array([[1, 0], [0.2, 0.8], [0.5, 0.5]], np.float16)
    P, known = table(np.array([0, 1, 2]), notes, pos, prob, 64)
    assert known.tolist() == [False, True, False]   # short, labelled, no label (row 3 not asked)
    assert P[0].sum() == 0 and abs(float(P[1, 1]) - 0.8) < 1e-3
