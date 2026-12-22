import { expect, test } from 'vitest'
import { quanvolve } from '../quantum/sim'
import { randomSpec } from '../quantum/spec'
import { cosFeatures, randomCosParams, rawFeatures } from './classical'

const image = Float64Array.from({ length: 16 }, (_, i) => i / 16)

test('raw features are the pixels in wire order: top-left, top-right, bottom-left, bottom-right', () => {
  const f = rawFeatures(image)
  expect(Array.from(f.slice(0, 4), (v) => v * 16)).toEqual([0, 2, 8, 10])
  expect(Array.from(f.slice(12, 16), (v) => v * 16)).toEqual([5, 7, 13, 15])
})

test('cosine features follow the formula and share the quantum layout', () => {
  const p = randomCosParams(5, 2)
  const f = cosFeatures(image, p)
  expect(f).toHaveLength(quanvolve(image, [randomSpec(1), randomSpec(2)]).length)
  const [w, b] = [p.w[6], p.b[6]] // channel 6, patch in row 1, column 0: pixels 8, 9, 12, 13
  expect(f[6 * 4 + 2]).toBeCloseTo(Math.cos((w[0] * 8 + w[1] * 9 + w[2] * 12 + w[3] * 13) / 16 + b), 12)
  for (const row of p.w) for (const v of row) expect(Math.abs(v)).toBeLessThanOrEqual(Math.PI)
  expect(randomCosParams(5, 2)).toEqual(p)
})
