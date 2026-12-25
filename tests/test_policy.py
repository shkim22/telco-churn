import pytest

from telco_churn.policy import Policy


def test_expected_value_by_hand():
    policy = Policy(save_rate=0.2, offer_cost=40, margin=0.6, horizon_months=12)
    # 0.5 * 0.2 * (100 * 0.6 * 12) - 40 = 32;  0.1 * 0.2 * 720 - 40 = -25.6
    assert policy.expected_value([0.5, 0.1], [100, 100]) == pytest.approx([32, -25.6])


def test_impossible_save_rate_is_rejected():
    with pytest.raises(ValueError):
        Policy(save_rate=20, offer_cost=40, margin=0.6, horizon_months=12)
