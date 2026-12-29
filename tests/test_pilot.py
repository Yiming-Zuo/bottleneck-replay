from types import SimpleNamespace
import numpy as np
import pytest
from bottleneck_replay.pilot import decision_opportunities, selection_opportunities

def test_distinguish_actions_zero_slots_fallback_and_heterogeneous_doses():

    def decision(a, b, dose, quota=2):
        return dict(current_decision=a, tuned_decision=b, decision=b, dose=dose, quota=quota)
    fixed = 'replay_below_threshold'
    unresolved = 'replay_unresolved'
    assert decision_opportunities({}, 0)['probability_doses_change'] == 0
    records = {1: decision(fixed, 'skip', 0), 2: decision('skip', unresolved, 2), 3: decision('skip', fixed, 0, 0)}
    r = decision_opportunities(records, 4)
    assert (r['positive_quota'], r['both_resolved'], r['skipped_positive_quota']) == (2, 1, 1)
    assert r['fallback_changes'] == r['resolved_changes'] == 1
    assert r['probability_doses_change'] == pytest.approx(2 / 3)
    assert decision_opportunities({1: records[1]}, 1)['probability_doses_change'] == 0

def test_stable_equal_ranking_does_not_identify_superior_score():
    plain = np.log([0.2, 0.4, 0.6, 0.8])
    tuned = np.log([0.9] * 4)
    plan = SimpleNamespace(admission_probe_repeats=2, gamma=0.5)
    r = SimpleNamespace(admission_edges=[0, 1], candidate_edges=[0, 1], fallback_reason=None, probe_log_acceptance={('admission_unaccelerated', 0): plain, ('selection_accelerated', 0): tuned, ('stability_unaccelerated_1', 0): plain, ('stability_accelerated_1', 0): tuned})
    info = selection_opportunities(r, 0, plan)
    assert not info['stable_score_difference'] and info['stable_count_difference']
    assert not info['replicates'][0]['score']['identifiable']
    for kind in ['selection_accelerated', 'stability_accelerated_1']:
        r.probe_log_acceptance[kind, 0] = np.log([0.21, 0.95, 0.98, 0.8])
    assert selection_opportunities(r, 0, plan)['stable_score_difference']
    r.fallback_reason = 'unstable_ranking'
    assert selection_opportunities(r, 0, plan)['stable_score_difference'] is None

def test_anchor_table_joins_only_matching_kernels_and_counts(tmp_path):
    import json
    from bottleneck_replay.anchor_summary import summarize
    run = tmp_path / 'example'
    run.mkdir()
    metadata = dict(stage='ALDP/reconstruction', depth=1, encoding='shared', seed=3, bank_seed=4)
    (run / 'run.json').write_text(json.dumps(metadata))
    probe = dict(stage='development_screen', depth=1, encoding='shared', completed=1000, bank='held.npz', frames=8192, seed=6, sigma_nm=0.002, plain=dict(log_mean_acceptance=[-0.5, -0.6, -0.7]), accelerated=dict(log_mean_acceptance=[-0.6, -0.7, -0.8]), log_predicted_ratio=-0.2)
    (run / 'probe-1000-b6.json').write_text(json.dumps(probe))
    assert list(summarize(tmp_path))[0]['example_prefix_gamma_half'] == 'zero_score'
    counts = dict(stage='development_counts', depth=1, encoding='shared', completed=1000, device='cpu', steps=100, seed=8, sigma_nm=0.002, backward_rule='apt_print', plain=dict(steps=100, round_trips=2, observed_rate_per_potential=0.002), accelerated=dict(steps=100, round_trips=0, observed_rate_per_potential=0.0))
    out = run / 'count-1000.json'
    out.write_text(json.dumps(counts))
    assert list(summarize(tmp_path))[0]['observed_eta_ratio'] == 0
    replicate = run / 'replicate-1000.json'
    replicate.write_text(json.dumps(dict(counts, seed=9)))
    assert [row['count_seed'] for row in summarize(tmp_path)] == [8, 9]
    replicate.write_text(json.dumps(counts))
    with pytest.raises(ValueError, match='repeated trajectory seed'):
        list(summarize(tmp_path))
    for changed in (dict(backward_rule='cmcd_control'), dict(seed=6), dict(completed=2000)):
        out.write_text(json.dumps(dict(counts, **changed)))
        with pytest.raises(ValueError, match='incompatible'):
            list(summarize(tmp_path))

def test_gate_and_permutation_opportunities_have_different_denominators():
    records = {j: dict(quota=2, dose=2, current_decision='replay_below_threshold', tuned_decision='replay_below_threshold', decision='replay_below_threshold') for j in range(3)}
    counts = decision_opportunities(records, 4)
    assert counts['prior_tasks'] == 4 and counts['with_memory'] == counts['positive_quota'] == 3
    assert counts['probability_doses_change'] == 0
    assert counts['both_resolved'] == 3 and counts['resolved_changes'] == 0
