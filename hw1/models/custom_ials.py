import numpy as np
from scipy.special import expit
from .ials import ImplicitALS


class CustomImplicitALS(ImplicitALS):
    def __init__(self, half_life_days=365, tau=1.0, prior_strength=10.0, **kwargs):
        super().__init__(**kwargs)
        self.half_life_days, self.tau = half_life_days, tau
        self.prior_strength = prior_strength

    def make_targets(self, data):
        f = data.frame
        u, r = f.user_idx.to_numpy(), f.rating.to_numpy()
        n = np.bincount(u, minlength=data.n_users)
        total = np.bincount(u, weights=r, minlength=data.n_users)
        mean = (total + self.prior_strength * r.mean()) / (n + self.prior_strength)
        preference = .5 + .5 * expit((r - mean[u]) / self.tau)
        age_days = np.maximum(0, (data.cutoff - f.timestamp.to_numpy()) / 86400)
        recency = .25 + .75 * np.exp2(-age_days / self.half_life_days)
        return (r >= 4) * preference * recency
