/** Pictures are drawn in greyscale: `min` is black and `max` is white. */
export function gray(value: number, min = 0, max = 1): number {
  const t = (value - min) / (max - min)
  return Math.round(255 * Math.min(1, Math.max(0, t)))
}

export const grayCss = (value: number, min = 0, max = 1) => {
  const g = gray(value, min, max)
  return `rgb(${g} ${g} ${g})`
}

/** Black or white, whichever reads better as text on this grey. */
export const textOnGray = (value: number, min = 0, max = 1) => (gray(value, min, max) > 118 ? 'black' : 'white')

/** Paint a square picture, one canvas pixel per value; CSS scales it up with hard edges. */
export function paintGray(canvas: HTMLCanvasElement, values: ArrayLike<number>, side: number, min = 0, max = 1) {
  canvas.width = side
  canvas.height = side
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const img = ctx.createImageData(side, side)
  for (let i = 0; i < side * side; i++) {
    const g = gray(values[i], min, max)
    img.data.set([g, g, g, 255], 4 * i)
  }
  ctx.putImageData(img, 0, 0)
}
