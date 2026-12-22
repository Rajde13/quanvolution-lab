import { expect, test } from 'vitest'
import { CYCLE, STILL, momentAt } from './timeline'

test('a picture arrives, is swept once from first to last patch, then stands finished', () => {
  expect(momentAt(0)).toMatchObject({ picture: 0, blend: 0, window: -1 })
  const seen = new Set<number>()
  for (let t = 0; t < CYCLE; t += 20) seen.add(momentAt(t).window)
  expect(seen.size).toBe(197) // every patch, and -1
  const still = momentAt(STILL)
  expect(still).toMatchObject({ picture: 0, blend: 1, window: -1 })
  expect(still.rise(0)).toBe(1)
  expect(still.rise(195)).toBe(1)
})

test('outputs never appear ahead of the window', () => {
  for (let t = 0; t < CYCLE; t += 130) {
    const m = momentAt(t)
    if (m.window >= 0) expect(m.rise(m.window + 1)).toBe(0)
  }
  expect(momentAt(CYCLE)).toMatchObject({ picture: 1, blend: 0 })
})
