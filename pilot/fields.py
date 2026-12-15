import re
from collections import defaultdict
from decimal import Decimal

MONEY = re.compile(r"(?<![\d.,-])(\d{1,4})\s*[.,]\s*(\d{2})(?!\d)")
UNIT = re.compile(
    r"\b(?:l[i1l]?t[eo]r|litre|grundpreis|je\s*(?:100|1\b)|kg\b|pro\s|100\s*(?:g|ml)\b)|/\s*(?:kg|l|100)|(?:kg|l)\s*=",
    re.IGNORECASE,
)
ROLES = [
    ("unit", UNIT),
    ("loyalty", re.compile("app\\b|karte|mitglied|club|treue|coupon", re.IGNORECASE)),
    ("regular", re.compile(r"\bstatt|bisher|regulär|normalpreis|uvp", re.IGNORECASE)),
    ("promo", re.compile(r"aktion|angebot|jetzt|sonderpreis", re.IGNORECASE)),
]
FIELDS = [
    "selling",
    "regular",
    "promo",
    "loyalty",
    "unit",
    "quantity",
    "membership",
    "article",
    "gtin",
    "barcode",
    "name",
]


def checksum(s):
    return (
        len(s) in (8, 12, 13, 14)
        and s.isascii()
        and s.isdigit()
        and len(set(s)) > 1
        and sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(s[::-1])) % 10
        == 0
    )


def parse(lines):
    values = defaultdict(set)
    issues = set()
    names = []
    pending = None
    for line in lines:
        t = line.strip()
        if not t:
            continue
        roles = [key for key, rx in ROLES if rx.search(t)]
        amounts = MONEY.findall(re.sub(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b", "", t))
        if "loyalty" in roles:
            values["membership"].add(t)
        qty = re.search(r"\b(?:ab\s+\d+|\d+\s*(?:für|stück|x\b))", t, re.IGNORECASE)
        if qty:
            values["quantity"].add(qty[0])
        if amounts and re.search(
            r"pfand|ersparnis|sparen|rabatt|%|prozent", t, re.IGNORECASE
        ):
            issues.add("excluded_secondary_amount")
            continue
        if amounts:
            if len(roles) > 1 or len(amounts) > 1:
                issues.add("ambiguous_layout")
            else:
                role = roles[0] if roles else pending or "selling"
                a, b = amounts[0]
                values[role].add(str(int(a)) + "." + b)
            pending = None
        elif roles:
            pending = roles[0]
        elif m := re.search(
            r"\b(?:art(?:ikel)?[. -]*(?:nr|nummer)|sku)[.: #]*(\d{4,14})\b",
            t,
            re.IGNORECASE,
        ):
            values["article"].add(m[1])
        elif m := re.fullmatch(r"(?:(?:ean|gtin)[: ]*)?(\d{8,14})", t, re.IGNORECASE):
            if checksum(m[1]) and not t.isdigit():
                values["gtin"].add(m[1])
            else:
                issues.add("invalid_or_unknown_code")
        elif (
            not qty
            and len(names) < 2
            and re.fullmatch(r"[^\W\d_][\w '&äöüß-]{3,}", t)
            and not re.search(r"\d|preis|pfand|rabatt|sorten", t, re.IGNORECASE)
        ):
            names.append(t)
    if names:
        values["name"].add(" ".join(names))
    out = {}
    for f in FIELDS:
        out[f] = next(iter(values[f])) if len(values[f]) == 1 else None
        if len(values[f]) > 1:
            issues.add("conflict_" + f)
    if values["promo"]:
        if values["selling"] and values["selling"] != values["promo"]:
            issues.add("ambiguous_layout")
        out["selling"] = out["promo"]
    if (
        issues.intersection(
            {
                "ambiguous_layout",
                "conflict_selling",
                "conflict_promo",
                "conflict_quantity",
            }
        )
        or out["quantity"]
        or pending in ("regular", "loyalty", "promo")
    ):
        out["selling"] = None
        issues.add("check_offer")
    # For an unambiguous single pack in ml, check the per-litre figure without repairing digits.
    packs = re.findall(r"(?<![\d.,])(\d{2,4})[ -]*ml\b", " ".join(lines), re.IGNORECASE)
    if (
        out["unit"]
        and out["selling"]
        and len(packs) == 1
        and int(packs[0])
        and any(re.search(r"l[i1l]?t[eo]r", t, re.IGNORECASE) for t in lines)
    ) and abs(
        Decimal(out["selling"]) * 1000 / int(packs[0]) - Decimal(out["unit"])
    ) > Decimal("0.01"):
        issues.add("inconsistent_unit")
        out["unit"] = None
    return out, sorted(issues)


def vote(views):
    result = {}
    reasons = set()
    evidence = {}
    for f in FIELDS:
        votes = defaultdict(list)
        for v in views:
            if value := v["fields"][f]:
                votes[value].append(v["crop"])
        evidence[f] = dict(votes)
        result[f] = None
        if len(votes) > 1:
            reasons.add("disagree_" + f)
        elif votes:
            value, paths = next(iter(votes.items()))
            if len(views) == 1 or len(paths) >= 2:
                result[f] = value
            else:
                reasons.add("single_view_" + f)
    for v in views:
        reasons.update(v["issues"])
    if "inconsistent_unit" in reasons:
        result["unit"] = None
    if (
        "check_offer" in reasons
        or any("disagree_" + f in reasons for f in ("promo", "quantity", "membership"))
        or any(v["fields"]["quantity"] for v in views)
    ):
        result["selling"] = None
    if not result["selling"]:
        reasons.add("review_price")
    if not (result["article"] or result["gtin"]):
        reasons.add("missing_identifier")
    if not result["name"]:
        reasons.add("review_name")
    return result, evidence, sorted(reasons)
