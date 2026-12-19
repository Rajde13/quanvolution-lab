/**
 * mulberry32: a small portable PRNG yielding floats in [0, 1).
 * Bit-identical to `mulberry32` in `src/quanvlab/circuits.py`, so a seed gives the same circuit in both.
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), a | 1)
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
