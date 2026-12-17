"""Plackett-Luce Bayesian multi-player OpenSkill rating engine (Weng-Lin 2011, zero dependencies).

Supports:
- 2-player head-to-head, N-player free-for-all podiums (e.g. 4-solver race/KOTH/sumo), and team matches
- Arbitrary ties (`ranks=[1, 1, 3, 4]`)
- Conservative skill leaderboard via `Rating.ordinal()` (`mu - 3 * sigma`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MU = 25.0
DEFAULT_SIGMA = 25.0 / 3.0
DEFAULT_BETA = 25.0 / 6.0
DEFAULT_TAU = 25.0 / 300.0
EPSILON = 1e-6


@dataclass(frozen=True)
class Rating:
    """Gaussian skill belief `N(mu, sigma^2)`."""

    mu: float = DEFAULT_MU
    sigma: float = DEFAULT_SIGMA

    def ordinal(self, z: float = 3.0) -> float:
        """Conservative display rating `mu - z * sigma`."""
        return self.mu - z * self.sigma

    def to_dict(self) -> dict[str, float]:
        return {
            "mu": round(self.mu, 4),
            "sigma": round(self.sigma, 4),
            "ordinal": round(self.ordinal(), 4),
        }


def rate(
    teams: list[list[Rating]],
    ranks: list[int] | None = None,
    *,
    beta: float = DEFAULT_BETA,
    tau: float = DEFAULT_TAU,
) -> list[list[Rating]]:
    """Compute one Plackett-Luce Bayesian rating update for `teams` ordered by `ranks` (lower rank = better).

    If `ranks` is omitted, `teams` is assumed already sorted from 1st place to last place with no ties.
    """
    n = len(teams)
    if n < 2:
        return [list(t) for t in teams]
    if ranks is None:
        ranks = list(range(1, n + 1))
    if len(ranks) != n:
        raise ValueError(f"ranks length ({len(ranks)}) must match teams length ({n})")

    beta_sq = beta * beta
    tau_sq = tau * tau

    # Apply dynamics variance `tau^2` before update so uncertainty never collapses to zero permanently
    inflated: list[list[Rating]] = [
        [Rating(r.mu, math.sqrt(r.sigma * r.sigma + tau_sq)) for r in team]
        for team in teams
    ]

    team_mu = [sum(r.mu for r in team) for team in inflated]
    team_sig_sq = [sum(r.sigma * r.sigma for r in team) for team in inflated]

    c = math.sqrt(sum(s2 + beta_sq for s2 in team_sig_sq))
    if c <= EPSILON:
        return inflated

    # Exponentiated scaled team strengths (shifted by max for numerical stability)
    scaled = [m / c for m in team_mu]
    max_s = max(scaled)
    exp_s = [math.exp(s - max_s) for s in scaled]

    # Plackett-Luce denominators sum_{q: rank[q] >= rank[j]} exp(mu_q / c)
    sum_q = [
        sum(exp_s[q] for q in range(n) if ranks[q] >= ranks[j])
        for j in range(n)
    ]
    # Tie counts a_j = |{q: rank[q] == rank[j]}|
    tie_count = [sum(1 for q in range(n) if ranks[q] == ranks[j]) for j in range(n)]

    updated: list[list[Rating]] = []
    for i in range(n):
        omega = 0.0
        delta = 0.0
        for q in range(n):
            if ranks[q] <= ranks[i]:
                denom = sum_q[q]
                if denom <= EPSILON:
                    continue
                p_iq = exp_s[i] / denom
                # Plackett-Luce score & Fisher information contribution
                weight = (1.0 / tie_count[q]) if ranks[q] == ranks[i] else 0.0
                omega += (weight - p_iq) / c
                delta += (p_iq * (1.0 - p_iq)) / (c * c)

        gamma = math.sqrt(team_sig_sq[i]) / c
        omega_i = team_sig_sq[i] * omega
        delta_i = max(0.0, gamma * team_sig_sq[i] * delta)

        new_team: list[Rating] = []
        for r in inflated[i]:
            s2 = r.sigma * r.sigma
            share = s2 / team_sig_sq[i] if team_sig_sq[i] > EPSILON else 1.0 / max(1, len(inflated[i]))
            new_mu = r.mu + share * omega_i
            new_sig_sq = s2 * max(EPSILON, 1.0 - share * delta_i)
            new_team.append(Rating(mu=new_mu, sigma=math.sqrt(new_sig_sq)))
        updated.append(new_team)

    return updated
