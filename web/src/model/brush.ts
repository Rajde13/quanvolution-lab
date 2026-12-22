/** Soft round brush on a square greyscale image; coordinates are in pixels. Returns a new image. */
export function stroke(
  image: Float32Array,
  side: number,
  from: [number, number],
  to: [number, number],
): Float32Array {
  const out = image.slice()
  const steps = Math.max(1, Math.ceil(Math.hypot(to[0] - from[0], to[1] - from[1]) * 2))
  for (let s = 0; s <= steps; s++) {
    const x = from[0] + ((to[0] - from[0]) * s) / steps
    const y = from[1] + ((to[1] - from[1]) * s) / steps
    for (let r = Math.max(0, Math.floor(y - 2)); r <= Math.min(side - 1, Math.floor(y + 2)); r++) {
      for (let c = Math.max(0, Math.floor(x - 2)); c <= Math.min(side - 1, Math.floor(x + 2)); c++) {
        const ink = Math.min(1, Math.max(0, 1.7 - Math.hypot(c + 0.5 - x, r + 0.5 - y)))
        out[r * side + c] = Math.max(out[r * side + c], ink)
      }
    }
  }
  return out
}
