"""Garman-Kohlhagen (Black-Scholes for FX) pricing, Greeks and implied vol.

The Garman-Kohlhagen model prices a European FX option on a spot rate S
(domestic units per one foreign unit) with strike K, time to expiry T (years),
domestic risk-free rate rd, foreign risk-free rate rf and volatility sigma:

    d1 = [ln(S/K) + (rd - rf + sigma^2 / 2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    Call = S * exp(-rf*T) * N(d1) - K * exp(-rd*T) * N(d2)
    Put  = K * exp(-rd*T) * N(-d2) - S * exp(-rf*T) * N(-d1)

where N is the standard normal CDF. Setting rf = 0 recovers the vanilla
Black-Scholes model on a non-dividend-paying asset.
"""

import math

from scipy.optimize import brentq
from scipy.stats import norm


def _validate(spot: float, strike: float, t: float, vol: float) -> None:
    """Raise ValueError on inputs outside the model's domain.

    Requires spot > 0, strike > 0, t >= 0 and vol > 0.
    """
    if spot <= 0:
        raise ValueError(f"spot must be positive, got {spot}")
    if strike <= 0:
        raise ValueError(f"strike must be positive, got {strike}")
    if t < 0:
        raise ValueError(f"time to expiry must be non-negative, got {t}")
    if vol <= 0:
        raise ValueError(f"volatility must be positive, got {vol}")


def _d1_d2(spot: float, strike: float, t: float, rd: float, rf: float,
           vol: float) -> tuple[float, float]:
    """Return the Garman-Kohlhagen quantiles (d1, d2).

        d1 = [ln(S/K) + (rd - rf + sigma^2/2) * T] / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)
    """
    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (rd - rf + 0.5 * vol ** 2) * t) / (vol * sqrt_t)
    return d1, d1 - vol * sqrt_t


def bs_price(spot: float, strike: float, t: float, rd: float, rf: float,
             vol: float, option_type: str) -> float:
    """Price a European FX option under Garman-Kohlhagen.

        Call = S * exp(-rf*T) * N(d1) - K * exp(-rd*T) * N(d2)
        Put  = K * exp(-rd*T) * N(-d2) - S * exp(-rf*T) * N(-d1)

    At T = 0 the option is worth its intrinsic value max(S-K, 0) for a call
    or max(K-S, 0) for a put.

    Args:
        spot: Spot FX rate S (domestic per foreign unit).
        strike: Strike rate K.
        t: Time to expiry in years.
        rd: Domestic (quote currency) continuously compounded risk-free rate.
        rf: Foreign (base currency) continuously compounded risk-free rate.
        vol: Annualised volatility sigma (e.g. 0.09 for 9%).
        option_type: "call" or "put".

    Returns:
        The option premium in domestic currency units per foreign unit.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    _validate(spot, strike, t, vol)
    if t == 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)

    d1, d2 = _d1_d2(spot, strike, t, rd, rf, vol)
    df_d = math.exp(-rd * t)  # domestic discount factor
    df_f = math.exp(-rf * t)  # foreign discount factor
    if option_type == "call":
        return spot * df_f * norm.cdf(d1) - strike * df_d * norm.cdf(d2)
    return strike * df_d * norm.cdf(-d2) - spot * df_f * norm.cdf(-d1)


def bs_greeks(spot: float, strike: float, t: float, rd: float, rf: float,
              vol: float, option_type: str) -> dict[str, float]:
    """Analytic Garman-Kohlhagen Greeks.

    With phi the standard normal pdf and N the standard normal CDF:

        delta_call = exp(-rf*T) * N(d1)
        delta_put  = -exp(-rf*T) * N(-d1)
        gamma      = exp(-rf*T) * phi(d1) / (S * sigma * sqrt(T))
        vega       = S * exp(-rf*T) * phi(d1) * sqrt(T)
        theta_call = -S*exp(-rf*T)*phi(d1)*sigma / (2*sqrt(T))
                     + rf*S*exp(-rf*T)*N(d1) - rd*K*exp(-rd*T)*N(d2)
        theta_put  = -S*exp(-rf*T)*phi(d1)*sigma / (2*sqrt(T))
                     - rf*S*exp(-rf*T)*N(-d1) + rd*K*exp(-rd*T)*N(-d2)
        rho_call   = K*T*exp(-rd*T)*N(d2)       (sensitivity to rd)
        rho_put    = -K*T*exp(-rd*T)*N(-d2)

    All Greeks are per unit change of the underlying variable: vega per
    1.00 of vol, theta per year, rho per 1.00 of rate. The API layer
    rescales them to per-1% / per-day for display.

    Returns:
        Dict with keys "delta", "gamma", "vega", "theta", "rho".
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    _validate(spot, strike, t, vol)
    if t == 0:
        raise ValueError("Greeks are undefined at expiry (t = 0)")

    d1, d2 = _d1_d2(spot, strike, t, rd, rf, vol)
    sqrt_t = math.sqrt(t)
    df_d = math.exp(-rd * t)
    df_f = math.exp(-rf * t)
    pdf_d1 = norm.pdf(d1)

    gamma = df_f * pdf_d1 / (spot * vol * sqrt_t)
    vega = spot * df_f * pdf_d1 * sqrt_t
    theta_common = -spot * df_f * pdf_d1 * vol / (2 * sqrt_t)

    if option_type == "call":
        delta = df_f * norm.cdf(d1)
        theta = (theta_common + rf * spot * df_f * norm.cdf(d1)
                 - rd * strike * df_d * norm.cdf(d2))
        rho = strike * t * df_d * norm.cdf(d2)
    else:
        delta = -df_f * norm.cdf(-d1)
        theta = (theta_common - rf * spot * df_f * norm.cdf(-d1)
                 + rd * strike * df_d * norm.cdf(-d2))
        rho = -strike * t * df_d * norm.cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(market_price: float, spot: float, strike: float, t: float,
                rd: float, rf: float, option_type: str,
                lo: float = 1e-6, hi: float = 5.0) -> float:
    """Back out implied volatility from a market price with Brent's method.

    Solves  bs_price(sigma) = market_price  for sigma on [lo, hi] using
    scipy.optimize.brentq. Because vega > 0, the price is strictly
    increasing in sigma and the root is unique when it exists.

    Args:
        market_price: Observed option premium (domestic units per foreign unit).
        lo, hi: Volatility bracket for the root search (defaults 1e-6 to 500%).

    Returns:
        Implied volatility as a decimal (e.g. 0.09 for 9%).

    Raises:
        ValueError: If the market price lies outside the no-arbitrage range
            attainable on the bracket (e.g. below intrinsic value).
    """
    if market_price <= 0:
        raise ValueError(f"market price must be positive, got {market_price}")

    def objective(vol: float) -> float:
        return bs_price(spot, strike, t, rd, rf, vol, option_type) - market_price

    f_lo, f_hi = objective(lo), objective(hi)
    if f_lo * f_hi > 0:
        raise ValueError(
            f"market price {market_price} is outside the attainable range "
            f"[{market_price + f_lo:.6g}, {market_price + f_hi:.6g}] "
            f"for vol in [{lo}, {hi}]"
        )
    return brentq(objective, lo, hi, xtol=1e-10)
