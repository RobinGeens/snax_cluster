"""FP8 (1-5-2, IEEE subnormals, RNE) add reference with the rounding of chisel-float FpUtils."""
from fractions import Fraction

EXP_W, SIG_W = 5, 2
BIAS = (1 << (EXP_W - 1)) - 1
EXP_MAX = (1 << EXP_W) - 1


def decode(bits: int) -> Fraction:
    sign = -1 if bits >> (EXP_W + SIG_W) else 1
    exp = (bits >> SIG_W) & EXP_MAX
    frac = bits & ((1 << SIG_W) - 1)
    assert exp != EXP_MAX, "inf/NaN operand"
    if exp == 0:
        return sign * Fraction(frac, 1 << SIG_W) * Fraction(2) ** (1 - BIAS)
    return sign * (1 + Fraction(frac, 1 << SIG_W)) * Fraction(2) ** (exp - BIAS)


def encode(value: Fraction, zero_sign: int = 0) -> int:
    if value == 0:
        return zero_sign << (EXP_W + SIG_W)
    sign = 1 if value < 0 else 0
    mag = abs(value)
    exp = 0  # floor(log2(mag))
    while mag >= Fraction(2) ** (exp + 1):
        exp += 1
    while mag < Fraction(2) ** exp:
        exp -= 1
    exp = max(exp, 1 - BIAS)  # subnormals share the smallest normal exponent
    scaled = mag / Fraction(2) ** (exp - SIG_W)  # in units of one LSB
    q, rem = divmod(scaled, 1)
    q = int(q)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and q & 1):
        q += 1
    if q >= 2 << SIG_W:
        q >>= 1
        exp += 1
    biased = exp + BIAS if q >= 1 << SIG_W else 0
    if biased >= EXP_MAX:
        return (sign << (EXP_W + SIG_W)) | (EXP_MAX << SIG_W)
    return (sign << (EXP_W + SIG_W)) | (biased << SIG_W) | (q & ((1 << SIG_W) - 1))


_ADD = {}


def add(a: int, b: int) -> int:
    key = (a, b)
    if key not in _ADD:
        s = decode(a) + decode(b)
        # IEEE: x + (-x) = +0 under RNE, (-0) + (-0) = -0
        zs = 1 if (a >> 7) and (b >> 7) else 0
        _ADD[key] = encode(s, zs)
    return _ADD[key]
