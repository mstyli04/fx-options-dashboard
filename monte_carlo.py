"""Monte Carlo simulation of FX rates under Geometric Brownian Motion.

Under the domestic risk-neutral measure an FX spot rate S follows

    dS = (rd - rf) * S dt + sigma * S dW

whose exact solution over a step dt is

    S_{t+dt} = S_t * exp[(rd - rf - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z],
    Z ~ N(0, 1)

Because the log-normal step is exact, prices are unbiased for any number of
time steps; more steps only refine the visual resolution of the paths.
"""

import math

import numpy as np


def simulate_gbm_paths(spot: float, t: float, rd: float, rf: float, vol: float,
                       n_paths: int, n_steps: int, seed: int | None = None,
                       antithetic: bool = False) -> np.ndarray:
    """Simulate GBM price paths with the exact log-normal discretisation.

        S_{k+1} = S_k * exp[(rd - rf - sigma^2/2) * dt + sigma * sqrt(dt) * Z_k]

    with dt = T / n_steps and Z_k i.i.d. standard normal.

    With antithetic=True only ceil(n_paths / 2) normal draws Z are generated;
    the remaining paths reuse -Z (antithetic variates). Each path i in the
    first half is mirrored by path i + ceil(n/2), and the negative correlation
    between mirrored payoffs reduces Monte Carlo variance for monotone
    payoffs such as vanilla calls and puts.

    Args:
        spot: Initial FX rate S0.
        t: Horizon in years.
        rd, rf: Domestic and foreign continuously compounded rates.
        vol: Annualised volatility sigma.
        n_paths: Number of simulated paths.
        n_steps: Number of time steps per path.
        seed: Optional RNG seed for reproducibility.
        antithetic: Use antithetic variates (mirrored normal draws).

    Returns:
        Array of shape (n_paths, n_steps + 1); column 0 equals `spot`.
    """
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if spot <= 0 or t <= 0 or vol <= 0:
        raise ValueError("spot, t and vol must all be positive")

    dt = t / n_steps
    rng = np.random.default_rng(seed)
    if antithetic:
        half = (n_paths + 1) // 2
        z_half = rng.standard_normal((half, n_steps))
        z = np.vstack([z_half, -z_half])[:n_paths]
    else:
        z = rng.standard_normal((n_paths, n_steps))
    log_increments = (rd - rf - 0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * z

    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = spot
    paths[:, 1:] = spot * np.exp(np.cumsum(log_increments, axis=1))
    return paths


def mc_option_price(spot: float, strike: float, t: float, rd: float, rf: float,
                    vol: float, option_type: str, n_paths: int, n_steps: int,
                    seed: int | None = None, antithetic: bool = False) -> dict:
    """Monte Carlo estimate of a European FX option price.

    The risk-neutral pricing formula is

        V = exp(-rd * T) * E[payoff(S_T)],
        payoff = max(S_T - K, 0) for a call, max(K - S_T, 0) for a put,

    estimated by the sample mean over simulated terminal prices. The standard
    error of the estimate is exp(-rd*T) * std(payoff) / sqrt(n_paths).

    With antithetic=True, mirrored payoff pairs are negatively correlated, so
    the standard error is computed over the pair means

        m_i = (payoff_i + payoff_i') / 2,
        SE  = exp(-rd*T) * std(m) / sqrt(n_pairs)

    which correctly captures the variance reduction (a naive per-path SE
    would ignore the correlation). For odd n_paths, the single unpaired path
    contributes to the price but is left out of the SE estimate.

    Returns:
        Dict with:
            "price": discounted mean payoff,
            "std_error": Monte Carlo standard error of the price,
            "terminal_prices": np.ndarray of simulated S_T values.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    paths = simulate_gbm_paths(spot, t, rd, rf, vol, n_paths, n_steps, seed,
                               antithetic=antithetic)
    terminal = paths[:, -1]
    if option_type == "call":
        payoff = np.maximum(terminal - strike, 0.0)
    else:
        payoff = np.maximum(strike - terminal, 0.0)

    discount = math.exp(-rd * t)
    price = discount * payoff.mean()
    if antithetic and n_paths >= 2:
        half = (n_paths + 1) // 2
        n_pairs = n_paths // 2
        pair_means = 0.5 * (payoff[:n_pairs] + payoff[half:half + n_pairs])
        std_error = discount * pair_means.std(ddof=1) / math.sqrt(n_pairs)
    else:
        std_error = discount * payoff.std(ddof=1) / math.sqrt(n_paths)
    return {"price": price, "std_error": std_error, "terminal_prices": terminal}
