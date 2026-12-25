"""Decide which customers are worth contacting."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    save_rate: float
    offer_cost: float
    margin: float
    horizon_months: int

    def __post_init__(self):
        if not (0 <= self.save_rate <= 1 and 0 <= self.margin <= 1):
            raise ValueError("save_rate and margin must be between 0 and 1")
        if self.offer_cost < 0 or self.horizon_months <= 0:
            raise ValueError("offer_cost must be >= 0 and horizon_months > 0")

    def expected_value(self, p_churn, monthly_charges) -> np.ndarray:
        """Expected $ from contacting each customer, net of the offer cost."""
        value_if_saved = np.asarray(monthly_charges) * self.margin * self.horizon_months
        return np.asarray(p_churn) * self.save_rate * value_if_saved - self.offer_cost
