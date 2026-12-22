import { expvals, quanvolve } from '../quantum/sim'
import type { CircuitSpec } from '../quantum/spec'

/** How far each of the 4 x 196 outputs moves away from what the filter gives for four black pixels, as a height 0-1. */
export function reactions(image: ArrayLike<number>, spec: CircuitSpec): number[] {
  const black = expvals(spec, [0, 0, 0, 0])
  return Array.from(quanvolve(image, [spec]), (z, i) => 0.05 + 0.95 * Math.min(1, Math.abs(z - black[Math.floor(i / 196)]) / 1.5))
}
