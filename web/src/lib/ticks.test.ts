import { expect, test } from 'vitest'
import { percent, ticks } from './ticks'

test('axis marks are round and cover the values', () => {
  expect(ticks([97.23, 98.75])).toEqual([97, 97.5, 98, 98.5, 99])
  expect(ticks([33.35, 96.8])).toEqual([20, 40, 60, 80, 100])
  expect(ticks([-1.46, 0.31])).toEqual([-1.5, -1, -0.5, 0, 0.5])
  expect(ticks([2, 2])).toEqual([2, 2.5])
})

test('a value on the axis in percent', () => {
  expect(percent(98, [97, 98, 99])).toBe(50)
  expect(percent(0, [-1, 0, 1, 2, 3])).toBe(25)
})
