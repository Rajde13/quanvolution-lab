import { expect, test } from 'vitest'
import { stroke } from './brush'

test('a stroke covers its whole path, fades at the edge, and leaves the old image alone', () => {
  const blank = new Float32Array(28 * 28)
  const drawn = stroke(blank, 28, [4.5, 10.5], [20.5, 10.5])
  for (let c = 4; c <= 20; c++) expect(drawn[10 * 28 + c]).toBe(1)
  expect(drawn[9 * 28 + 12]).toBeCloseTo(0.7, 1)
  expect(drawn[14 * 28 + 12]).toBe(0)
  expect(blank.every((v) => v === 0)).toBe(true)
})

test('drawing past the border is safe', () => {
  expect(stroke(new Float32Array(28 * 28), 28, [-3, -3], [40, 40])).toHaveLength(784)
})
