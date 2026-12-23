const SIDE = 28
const BOX = 20
const MIDDLE = SIDE / 2

/**
 * Places a drawing the way the MNIST digits were placed: scaled so its longer side is 20 pixels, with its centre of
 * mass in the middle. The models have only ever seen digits like that.
 */
export function centreDigit(image: Float32Array): Float32Array {
  let [total, x, y] = [0, 0, 0]
  let [left, right, top, bottom] = [SIDE, -1, SIDE, -1]
  image.forEach((v, i) => {
    if (v === 0) return
    const [r, c] = [Math.floor(i / SIDE), i % SIDE]
    total += v
    x += v * (c + 0.5)
    y += v * (r + 0.5)
    left = Math.min(left, c)
    right = Math.max(right, c)
    top = Math.min(top, r)
    bottom = Math.max(bottom, r)
  })
  if (!total) return image
  const scale = Math.min(3, BOX / (Math.max(right - left, bottom - top) + 1)) // a dot stays a dot
  const pixel = (r: number, c: number) => (r < 0 || c < 0 || r >= SIDE || c >= SIDE ? 0 : image[r * SIDE + c])
  const between = (py: number, px: number) => {
    const [r, c] = [Math.floor(py - 0.5), Math.floor(px - 0.5)]
    const [dr, dc] = [py - 0.5 - r, px - 0.5 - c]
    return (
      (1 - dr) * ((1 - dc) * pixel(r, c) + dc * pixel(r, c + 1)) +
      dr * ((1 - dc) * pixel(r + 1, c) + dc * pixel(r + 1, c + 1))
    )
  }
  return image.map((_, i) => {
    const [r, c] = [Math.floor(i / SIDE), i % SIDE]
    let sum = 0 // of four points inside the pixel, so shrinking does not skip thin lines
    for (const dr of [0.25, 0.75]) {
      for (const dc of [0.25, 0.75]) {
        sum += between((r + dr - MIDDLE) / scale + y / total, (c + dc - MIDDLE) / scale + x / total)
      }
    }
    return sum / 4
  })
}
