import { expect, test } from 'vitest'
import { layoutOps } from './layout'
import { randomSpec } from './spec'

test('gates never overlap: ops in one column use separate wire ranges, and order per wire is kept', () => {
  for (const entangler of ['none', 'ring', 'all'] as const) {
    const { ops } = randomSpec(3, 3, entangler)
    const { columns, count } = layoutOps(ops)
    expect(Math.max(...columns)).toBe(count - 1)
    const lastColumn = [-1, -1, -1, -1]
    ops.forEach((op, i) => {
      for (let w = Math.min(...op.wires); w <= Math.max(...op.wires); w++) {
        expect(columns[i]).toBeGreaterThan(lastColumn[w])
        lastColumn[w] = columns[i]
      }
    })
  }
})
