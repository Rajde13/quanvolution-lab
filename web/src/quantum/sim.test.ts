import { describe, expect, it } from 'vitest'
import golden from './__fixtures__/golden.json'
import { mulberry32 } from './rng'
import { parseSpec, randomSpec, type CircuitSpec } from './spec'
import {
  applyOp,
  applyPart,
  blochVectors,
  encode,
  expvals,
  expvalsFromProbs,
  meyerWallach,
  probabilities,
  quanvolve,
  run,
  runSteps,
  sampleExpvals,
} from './sim'

const ATOL = golden.atol

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, atol = ATOL) {
  expect(actual.length).toBe(expected.length)
  for (let i = 0; i < expected.length; i++) expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(atol)
}

describe('mulberry32 matches Python bit for bit', () => {
  for (const { seed, values } of golden.rng as { seed: number; values: number[] }[]) {
    it(`seed ${seed}`, () => {
      const rng = mulberry32(seed)
      expect(values.map(() => rng())).toEqual(values)
    })
  }
})

interface GoldenCase {
  spec: unknown
  patch: number[]
  steps: [number, number][][]
  probs: number[]
  expvals: number[]
  meyer_wallach: number[]
}

describe('golden cases from Python', () => {
  for (const c of golden.cases as unknown as GoldenCase[]) it(`${(c.spec as CircuitSpec).name}`, () => {
    const spec = parseSpec(c.spec)
    // the browser regenerates the identical circuit from the seed
    expect(randomSpec(spec.seed as number, spec.depth, spec.entangler)).toEqual(spec)

    const steps = runSteps(spec, c.patch)
    expect(steps).toHaveLength(spec.ops.length + 1)
    steps.forEach((s, k) => {
      expectClose(s.re, c.steps[k].map((z) => z[0]))
      expectClose(s.im, c.steps[k].map((z) => z[1]))
      expect(Math.abs(meyerWallach(s) - c.meyer_wallach[k])).toBeLessThanOrEqual(1e-9)
    })
    expectClose(probabilities(steps[steps.length - 1]), c.probs)
    expectClose(expvals(spec, c.patch), c.expvals)
  })
})

describe('golden noisy cases (density matrices live on the API; checked there)', () => {
  it('fixture carries the noisy cases for the API tests', () => {
    expect(golden.noisy.length).toBeGreaterThan(0)
  })
})

describe('physics sanity', () => {
  it('with all angles zero, <Z_w> = cos(pi x_w)', () => {
    const spec: CircuitSpec = randomSpec(0, 1, 'none')
    spec.ops.forEach((op) => (op.param = 0))
    const x = [0, 0.25, 0.5, 1]
    expectClose(expvals(spec, x), x.map((v) => Math.cos(Math.PI * v)), 1e-12)
  })

  it('states stay normalised', () => {
    const spec = randomSpec(3, 4, 'all')
    for (const s of runSteps(spec, [0.2, 0.4, 0.6, 0.8])) {
      const total = probabilities(s).reduce((a, b) => a + b, 0)
      expect(total).toBeCloseTo(1, 12)
    }
  })

  it('product states have zero entanglement', () => {
    expect(meyerWallach(encode([0.3, 0.6, 0.1, 0.9]))).toBeCloseTo(0, 12)
  })

  it('shot estimates converge to the exact values', () => {
    const spec = randomSpec(2, 2, 'ring')
    const p = probabilities(run(spec, [0.1, 0.5, 0.9, 0.3]))
    const est = sampleExpvals(p, 200_000, mulberry32(1))
    expectClose(est, expvalsFromProbs(p), 0.01)
  })
})

describe('quanvolve', () => {
  it('lays out channels as Python does: [4F, 14, 14], channel 4f + w', () => {
    const rng = mulberry32(5)
    const image = Float64Array.from({ length: 784 }, () => rng())
    const specs = [randomSpec(1, 2, 'ring'), randomSpec(2, 1, 'all')]
    const out = quanvolve(image, specs)
    expect(out).toHaveLength(8 * 14 * 14)
    const r = 5
    const c = 9
    const top = 2 * r * 28 + 2 * c
    const patch = [image[top], image[top + 1], image[top + 28], image[top + 29]]
    specs.forEach((spec, f) => {
      const z = expvals(spec, patch)
      for (let w = 0; w < 4; w++) expect(out[(4 * f + w) * 196 + r * 14 + c]).toBeCloseTo(z[w], 12)
    })
  })

  it('rejects images that are not square with an even side', () => {
    expect(() => quanvolve(new Float64Array(27 * 27), [randomSpec(0)])).toThrow()
  })
})

describe('blochVectors', () => {
  const bloch = (ops: CircuitSpec['ops']) => {
    const state = encode([0, 0, 0, 0])
    ops.forEach((op) => applyOp(state, op))
    return blochVectors(state)
  }

  it('points the right way for one-qubit gates', () => {
    expectClose(blochVectors(encode([0, 1, 0.5, 0])).flat(), [0, 0, 1, 0, 0, -1, 1, 0, 0, 0, 0, 1], 1e-12)
    // RX by a quarter turn takes |0> to -y
    expectClose(bloch([{ gate: 'RX', wires: [0], param: Math.PI / 2 }])[0], [0, -1, 0], 1e-12)
  })

  it('has the measured averages as its height, and shrinks to nothing for a Bell pair', () => {
    const spec = randomSpec(3)
    const patch = [0.1, 0.8, 0.4, 0.6]
    expectClose(blochVectors(run(spec, patch)).map((v) => v[2]), expvals(spec, patch), 1e-12) // prettier-ignore
    const bell = bloch([{ gate: 'RY', wires: [0], param: Math.PI / 2 }, { gate: 'CNOT', wires: [0, 1] }]) // prettier-ignore
    expectClose([...bell[0], ...bell[1]], [0, 0, 0, 0, 0, 0], 1e-12)
  })
})

describe('applyPart', () => {
  const start = () => run(randomSpec(5), [0.3, 0.9, 0.2, 0.6])
  const flat = (s: { re: Float64Array; im: Float64Array }) => [...s.re, ...s.im]

  it.each(randomSpec(5).ops.map((op) => [op.gate + op.wires.join(''), op] as const))('%s: nothing, halves, whole', (_, op) => {
    const none = start()
    applyPart(none, op, 0)
    expectClose(flat(none), flat(start()), 1e-12)
    const [whole, halves, exact] = [start(), start(), start()]
    applyPart(whole, op, 1)
    applyPart(halves, op, 0.5)
    applyPart(halves, op, 0.5)
    applyOp(exact, op)
    expectClose(flat(whole), flat(exact), 1e-12)
    expectClose(flat(halves), flat(exact), 1e-12)
  })
})
