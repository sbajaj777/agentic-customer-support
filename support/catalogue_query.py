import re
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

INR_PER_USD = Decimal(85)  # Fixed demo conversion.
PRODUCT_TYPES = {
    "Audio": ("Headphones", "Earbuds", "Speakers"),
    "Computing": ("Laptop", "Keyboard", "Monitor"),
    "Home": ("Coffee Maker", "Kettle", "Lamp"),
    "Outdoor": ("Backpack", "Tent", "Lantern"),
    "Office": ("Desk", "Chair", "Notebook"),
}
ALIASES = {
    "Headphones": r"head[ -]?phones?|headsets?",
    "Earbuds": r"earbuds?|earphones?",
    "Speakers": r"speakers?",
    "Coffee Maker": r"coffee makers?|coffee machines?",
}
BUYING = re.compile(r"\b(?:suggest|recommend|shop for|buy|looking for|show me|find me|what .+ can i (?:get|buy))\b", re.I)
LIMIT = re.compile(
    r"(?:(?P<limit>under|below|less than|cheaper than|within|up to|at most|no more than|max(?:imum)?(?: budget)?(?: of)?|budget(?: of)?)\s+)?"
    r"(?P<symbol>₹|\$|rs\.?|inr|usd)?\s*(?P<amount>\d[\d,]*(?:\.\d{1,2})?)"
    r"\s*(?P<suffix>rupees?|inr|usd|dollars?)?\b", re.I,
)


def catalogue_filters(query):
    for category, kinds in PRODUCT_TYPES.items():
        for kind in kinds:
            if re.search(rf"\b(?:{ALIASES.get(kind, re.escape(kind) + 's?')})\b", query, re.I):
                return {"term": kind, "category": category}
    for category in PRODUCT_TYPES:
        if re.search(rf"\b{category}\b", query, re.I):
            return {"term": category, "category": category}
    return {}


def catalogue_budget(query, default_currency="USD"):
    for match in LIMIT.finditer(query):
        limit, symbol, value, suffix = match.groups()
        if not (limit or symbol or suffix):
            continue
        currency = (symbol or suffix or default_currency).upper()
        currency = "INR" if currency in {"₹", "INR", "RS", "RS.", "RUPEE", "RUPEES"} else "USD"
        cents = Decimal(value.replace(",", "")) * 100 / (INR_PER_USD if currency == "INR" else 1)
        strict = (limit or "").lower() in {"under", "below", "less than", "cheaper than"}
        max_cents = int(cents.to_integral_value(rounding=ROUND_CEILING if strict else ROUND_FLOOR)) - int(strict)
        return {"max_cents": min(max_cents, 2**63 - 1), "currency": currency}
    return {}


def price(cents, currency):
    if currency == "INR":
        return f"₹{Decimal(cents) * INR_PER_USD / 100:,.2f}"
    return f"${Decimal(cents) / 100:,.2f}"
