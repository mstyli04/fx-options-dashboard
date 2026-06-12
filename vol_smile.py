"""Simulated FX volatility smile.

Real FX option chains aren't available from free APIs (Yahoo only carries
chains for listed equity-style products), so this module generates a
realistic smile from a parametric curve in log-moneyness:

    x        = ln(K / F),  F = S * exp((rd - rf) * T)   (forward rate)
    sigma(K) = atm_vol + skew * x + curvature * x^2

floored at a small positive value. `skew` tilts the smile (negative skew is
typical of e.g. GBPUSD risk reversals favouring downside), `curvature` lifts
both wings — the classic FX "smile" shape.

The dashboard prices a chain of calls off this curve, then backs implied
vols out of those prices with Brent's method, demonstrating the round trip
market price -> implied vol.
"""

import math

import numpy as np

from black_scholes import bs_price

_MIN_VOL = 1e-4


def smile_vol(strike: float, spot: float, t: float, rd: float, rf: float,
              atm_vol: float, skew: float, curvature: float) -> float:
    """Volatility at a given strike from the parametric smile.

        sigma(K) = max(atm_vol + skew * x + curvature * x^2, 1e-4),
        x = ln(K / F),  F = S * exp((rd - rf) * T)

    Args:
        strike: Strike rate K.
        atm_vol: Volatility at the forward (x = 0).
        skew: Linear tilt in log-moneyness (negative = higher vol below forward).
        curvature: Quadratic wing lift; positive produces a smile.

    Returns:
        Annualised volatility as a decimal, floored at 1e-4.
    """
    forward = spot * math.exp((rd - rf) * t)
    x = math.log(strike / forward)
    return max(atm_vol + skew * x + curvature * x ** 2, _MIN_VOL)


def generate_smile_chain(spot: float, t: float, rd: float, rf: float,
                         atm_vol: float, skew: float, curvature: float,
                         n_strikes: int = 15, width: float = 0.15) -> dict:
    """Generate a simulated option chain exhibiting a volatility smile.

    Strikes are spaced evenly on [F*(1-width), F*(1+width)] around the
    forward F. Each call is priced under Garman-Kohlhagen at its own
    smile volatility sigma(K), producing the "market prices" the implied
    vol tab then inverts.

    Returns:
        Dict with parallel lists:
            "strikes": ascending strike rates,
            "smile_vols": the true sigma(K) used to price each strike,
            "market_prices": Garman-Kohlhagen call premiums at sigma(K).
    """
    forward = spot * math.exp((rd - rf) * t)
    strikes = np.linspace(forward * (1 - width), forward * (1 + width), n_strikes)
    vols = [smile_vol(k, spot, t, rd, rf, atm_vol, skew, curvature) for k in strikes]
    prices = [bs_price(spot, k, t, rd, rf, v, "call") for k, v in zip(strikes, vols)]
    return {
        "strikes": strikes.tolist(),
        "smile_vols": vols,
        "market_prices": prices,
    }
