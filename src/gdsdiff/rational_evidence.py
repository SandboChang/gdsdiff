"""Lossless coverage evidence for the order-independent convention."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from .config import LayerSpec

RationalPoint = tuple[int | Fraction, int | Fraction]
RationalRing = tuple[RationalPoint, ...]


@dataclass(frozen=True)
class RationalArea:
    """A denominator-grouped sum of twice-area terms, with no big common denominator."""

    terms: tuple[tuple[int, int], ...] = ((0, 1),)

    def to_json(self) -> dict[str, list[list[str]]]:
        return {"twice_dbu2_terms": [[str(n), str(d)] for n, d in self.terms]}

    @classmethod
    def from_json(cls, value) -> RationalArea:
        if not isinstance(value, dict) or set(value) != {"twice_dbu2_terms"}:
            raise ValueError("expected rational area terms")
        terms = value["twice_dbu2_terms"]
        if not isinstance(terms, list) or not terms:
            raise ValueError("missing rational area terms")
        last = 0
        parsed = []
        for term in terms:
            if not isinstance(term, list) or len(term) != 2 or any(not isinstance(n, str) for n in term):
                raise ValueError("invalid rational area term")
            n, d = map(int, term)
            if d <= last or (not last and d != 1) or (d != 1 and not 0 < n < d):
                raise ValueError("rational area terms are not denominator-grouped")
            parsed.append((n, d))
            last = d
        return cls(tuple(parsed))

    @classmethod
    def sum(cls, values) -> RationalArea:
        whole = 0
        residual = {}
        for value in values:
            for n, d in value.terms:
                carry, num = divmod(n, d)
                whole += carry
                if num:
                    factor = gcd(num, d)
                    num, den = num // factor, d // factor
                    carry, num = divmod(num + residual.get(den, 0), den)
                    whole += carry
                    if num:
                        residual[den] = num
                    else:
                        residual.pop(den, None)
        return cls(((whole, 1), *((num, den) for den, num in sorted(residual.items()))))


@dataclass(frozen=True)
class RationalComponent:
    layer: LayerSpec
    addition: bool
    allowed: bool
    rings: tuple[RationalRing, ...]
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class RationalLayerDiff:
    layer: LayerSpec
    old_minus_new: tuple[RationalComponent, ...]
    new_minus_old: tuple[RationalComponent, ...]


@dataclass(frozen=True)
class RationalExactResult:
    layers: tuple[RationalLayerDiff, ...]


@dataclass(frozen=True)
class RationalLayerPolicy:
    layer: LayerSpec
    expected_components: tuple[RationalComponent, ...]
    unexpected_components: tuple[RationalComponent, ...]


@dataclass(frozen=True)
class RationalPolicyResult:
    layers: tuple[RationalLayerPolicy, ...]
