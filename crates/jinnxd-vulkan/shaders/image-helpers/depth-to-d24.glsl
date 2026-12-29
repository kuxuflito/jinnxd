// The console rounds the exact product with 2^24 - 1 to nearest, with halves up.
// Two 32-bit words hold the product so the device does not need float64.
uint depthToD24(uint bits)
{
    const uint POSITIVE_INFINITY = 0x7F800000u;
    const uint POSITIVE_ONE = 0x3F800000u;
    if (bits > POSITIVE_INFINITY)
    {
        return 0u; // Negative values and NaNs round to zero.
    }

    if (bits >= POSITIVE_ONE)
    {
        return 0xFFFFFFu;
    }

    // depth = mantissa * 2^-shift exactly (24 <= shift <= 149, as depth < 1).
    uint exponent = bits >> 23;
    uint mantissa = exponent == 0u ? bits & 0x7FFFFFu : (bits & 0x7FFFFFu) | 0x800000u;
    int shift = exponent == 0u ? 149 : 150 - int(exponent);

    if (shift >= 50)
    {
        return 0u; // The product is less than half of the rounding unit.
    }

    uint hi, lo;
    umulExtended(mantissa, 0xFFFFFFu, hi, lo);

    // + 2^(shift - 1), carried across the two words.
    int halfBit = shift - 1;
    uint addLo = halfBit < 32 ? (1u << halfBit) : 0u;
    uint addHi = halfBit >= 32 ? (1u << (halfBit - 32)) : 0u;
    uint sumLo = lo + addLo;
    uint sumHi = hi + addHi + (sumLo < lo ? 1u : 0u);

    // >> shift (24 <= shift <= 49).
    return shift >= 32 ? sumHi >> (shift - 32) : (sumLo >> shift) | (sumHi << (32 - shift));
}
