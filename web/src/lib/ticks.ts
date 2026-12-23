/** Round axis marks (steps of 1, 2 or 5 times a power of ten) that cover all values; the first and last are the axis ends. */
export function ticks(values: number[], count = 4): number[] {
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const rough = (hi - lo || 1) / count
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = power * ([1, 2, 5].find((m) => m * power >= rough) ?? 10)
  const first = Math.floor(lo / step + 1e-9)
  const last = Math.max(first + 1, Math.ceil(hi / step - 1e-9))
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)))
}

/** Where a value sits on an axis, in percent. */
export const percent = (value: number, axis: number[]) => (100 * (value - axis[0])) / (axis[axis.length - 1] - axis[0])
