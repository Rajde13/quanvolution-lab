import { describe, expect, it } from 'vitest'
import { blochVectors, expvals } from '../../quantum/sim'
import { circuitSpecs } from '../../quantum/spec'
import { stateAt, walkFrame } from './walk'

const [spec] = circuitSpecs(7, 1, 2, 'all')
const n = spec.ops.length
const patch = [0.9, 0.35, 0.1, 0.7]
const shown = { image: new Array(784).fill(0), outputs: new Array(784).fill(0.5), patch }
const flat = (v: number[][]) => v.flat()

describe('the walk', () => {
  it('starts with every arrow up and ends on what the simulator measures', () => {
    expect(flat(walkFrame(spec, shown, 90, -1).arrows)).toEqual(flat([0, 1, 2, 3].map(() => [0, 0, 1])))
    const z = walkFrame(spec, shown, 90, n + 1).arrows.map((a) => a[2])
    expvals(spec, patch).forEach((v, q) => expect(z[q]).toBeCloseTo(v, 12))
  })

  it('never jumps: a small move along the walk is a small move of the arrows', () => {
    const step = 0.01
    let before = flat(walkFrame(spec, shown, 90, -1).arrows)
    for (let pos = -1 + step; pos <= n + 1; pos += step) {
      const after = flat(walkFrame(spec, shown, 90, pos).arrows)
      after.forEach((v, i) => expect(Math.abs(v - before[i])).toBeLessThan(0.12))
      before = after
    }
  })

  it('draws each path from where the arrow was to where it is', () => {
    for (let step = 1; step <= n; step++) {
      const start = blochVectors(stateAt(spec, patch, step - 1))
      const end = blochVectors(stateAt(spec, patch, step))
      const { marks, link } = walkFrame(spec, shown, 90, step)
      const op = spec.ops[step - 1]
      expect(link && [link.from, link.to]).toEqual(op.gate === 'CNOT' ? op.wires : undefined)
      const paths = marks.filter((m) => m.look === 'path')
      expect(paths.map((p) => p.qubit)).toEqual(op.wires)
      for (const { qubit, points } of paths) {
        points[0].forEach((v, k) => expect(v).toBeCloseTo(start[qubit][k], 10))
        points.at(-1)!.forEach((v, k) => expect(v).toBeCloseTo(end[qubit][k], 10))
      }
    }
  })

  it('points out no gate while rushing past it', () => {
    const { marks, link } = walkFrame(spec, shown, 90, 5, true)
    expect(marks).toEqual([])
    expect(link).toBeUndefined()
  })

  it('shows the outputs only once they are measured', () => {
    expect(Math.max(...Array.from(walkFrame(spec, shown, 90, n).outputs))).toBe(0)
    expect(Math.min(...Array.from(walkFrame(spec, shown, 90, n + 1).outputs))).toBe(0.5)
  })
})
