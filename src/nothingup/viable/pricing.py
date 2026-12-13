"""What a customer pays for a training run (7 December 2026, Justin).

Nothing Up My Sleeve, the company limited by guarantee, sells the training itself. It replaces the 10% donation
(``s5_policy/donation.py``, removed): a non-profit that sells cannot donate to itself. Instead the price is worked out
backwards from the compute:

- the non-profit keeps ``compute / (1 - MARGIN)``: $90 of compute leaves $100, of which $10 runs the non-profit;
- the card fee goes on top, so Stripe's cut never comes out of the $100. It is part of the price, not a separate
  "card fee" line, because a separate line would be a surcharge;
- GST goes on top only when the non-profit is registered for it (``NOTHINGUP_GST_REGISTERED=1``; off until turnover nears
  $150,000) *and* the customer is in Australia. Services sold to someone overseas carry no GST.

Worked case, $90 of compute: $102.03 from an Australian card, $103.94 from an overseas one, $112.43 from an
Australian customer once registered. The margin is a margin: nothing here calls it a donation.

Nothing here moves money. The amounts are in the currency the compute is quoted in (US dollars, Vast's).
ponytail: the card's country is taken to be the customer's country; Stripe tells us the real one at checkout.
"""

from __future__ import annotations

import os
import re
from decimal import ROUND_HALF_UP, Decimal

MARGIN = Decimal("0.10")
# Stripe Australia's card pricing, (percent, fixed), as of the last check: domestic 1.7% + 30c, international 3.5% + 30c.
CARD_FEES = {"domestic": (Decimal("0.017"), Decimal("0.30")), "international": (Decimal("0.035"), Decimal("0.30"))}
GST_RATE = Decimal("0.10")
HOME = "AU"
CENT = Decimal("0.01")
DEFAULT_USD_TO_AUD = Decimal("1.55")
_COUNTRY = re.compile(r"[A-Z]{2}")


def usd_to_aud_rate() -> float:
    """Exchange rate converting USD compute quotes into AUD (`NOTHINGUP_USD_TO_AUD`, default 1.55)."""
    raw = os.environ.get("NOTHINGUP_USD_TO_AUD", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return float(DEFAULT_USD_TO_AUD)


def usd_to_aud(amount_usd: float, *, rate: float | None = None) -> float:
    """Convert a USD compute amount to AUD, rounded to 2 decimal places."""
    r = Decimal(str(rate if rate is not None else usd_to_aud_rate()))
    return float(_cents(Decimal(str(amount_usd)) * r))


def quote_aud(compute_usd: float, country: str | None = "AU", *, registered: bool | None = None, rate: float | None = None) -> dict:
    """Price a USD compute quote natively in Australian dollars (AUD), applying Stripe AU's 30c AUD fixed fee accurately."""
    fx = rate if rate is not None else usd_to_aud_rate()
    comp_aud = usd_to_aud(compute_usd, rate=fx)
    q = quote(comp_aud, country, registered=registered)
    return {**q, "currency": "AUD", "usd_to_aud": fx, "compute_usd": round(float(compute_usd), 2)}


def gst_registered() -> bool:
    """Whether the non-profit charges GST yet. Off until it registers; one env var, read on every quote."""
    return os.environ.get("NOTHINGUP_GST_REGISTERED") == "1"


def country_code(raw: object) -> str | None:
    """An ISO 3166-1 alpha-2 code (``AU``, ``NZ``, ``DE``), upper-cased, or None for anything else."""
    c = str(raw or "").strip().upper()
    return c if _COUNTRY.fullmatch(c) else None


def _cents(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def quote(compute: float, country: str | None, *, registered: bool | None = None) -> dict:
    """The price for ``compute`` dollars of compute, sold to a customer in ``country``, with every line named.

    ``keep`` (price less card fee and GST) is never below ``compute + margin``: the price rounds to the cent and
    moves up a cent when rounding would cost the non-profit."""
    c = Decimal(str(compute))
    if c < 0:
        raise ValueError("compute cannot be negative")
    home = country_code(country) == HOME
    pct, fixed = CARD_FEES["domestic" if home else "international"]
    gst = (gst_registered() if registered is None else registered) and home
    gst_share = GST_RATE / (1 + GST_RATE) if gst else Decimal(0)  # 1/11 of a GST-inclusive price
    net = c / (1 - MARGIN)
    price = _cents((net + fixed) / (1 - pct - gst_share))
    while True:
        fee = _cents(price * pct + fixed)
        tax = _cents(price * gst_share)
        if price - fee - tax >= _cents(net):
            break
        price += CENT
    return {
        "compute": float(_cents(c)),
        "margin": float(_cents(net) - _cents(c)),
        "card_fee": float(fee),
        "gst": float(tax),
        "price": float(price),
        "keep": float(price - fee - tax),
        "card": "domestic" if home else "international",
        "gst_charged": gst,
    }


def terms() -> dict:
    """The rule in words and numbers, for the page that shows a price."""
    return {
        "margin": float(MARGIN),
        "card_fees": {k: {"percent": float(p), "fixed": float(f)} for k, (p, f) in CARD_FEES.items()},
        "gst_rate": float(GST_RATE),
        "gst_registered": gst_registered(),
        "seller": "Nothing Up My Sleeve, a company limited by guarantee and a not-for-profit",
        "says": (
            "The price covers the compute plus 10% to run Nothing Up My Sleeve, a not-for-profit. The card fee is "
            "part of the price, and GST is added for customers in Australia once we are registered for it."
        ),
    }
