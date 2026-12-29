import numpy as np
import pytest
from bottleneck_replay.pilot_response import compare, contrasts, response

def test_ak_effect_uses_immediately_preceding_model_for_both_old_molecules():
    assert contrasts('ALDP') == contrasts('AP') == [('ALDP', 'AP'), ('AP', 'AK')]
    assert contrasts('AK') == [('AP', 'AK')]
    logs = {t: np.full((2, 10, 3), np.log(v)) for t, v in (('ALDP', 0.4), ('AP-stage1', 0.3), ('AP', 0.2), ('AK-stage1', 0.1), ('AK', 0.2))}
    rows = compare('AP', logs)
    assert [r['role'] for r in rows] == ['new', 'new', 'old', 'old']
    assert rows[1]['pooled']['delta_log_p'] == pytest.approx(np.log(5.5 / 13))
    assert rows[2]['pooled']['delta_S'] == pytest.approx(0.3)
    assert rows[3]['pooled']['delta_log_p'] == 0
    assert rows[3]['pooled']['delta_loss'] == 0
    with pytest.raises(ValueError):
        compare('AK', {k: v[:1] for k, v in logs.items()})

def test_clips_before_averaging_and_uses_raw_log_ratio_for_loss():
    row = response(np.array([[1.0, -1.0], [np.log(0.5), -1.0]]))
    np.testing.assert_allclose(row['acceptance'], [0.75, np.exp(-1)])
    assert row['mean_path_loss'] == pytest.approx((1 + np.log(2)) / 8)
    with pytest.raises(ValueError):
        response([[np.inf]])
