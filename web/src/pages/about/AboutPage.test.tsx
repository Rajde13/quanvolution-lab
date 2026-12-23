// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, test } from 'vitest'
import { N_RUNS, N_SETTINGS } from '../../model/results'
import { expvals } from '../../quantum/sim'
import { circuitSpecs, type Entangler } from '../../quantum/spec'
import { AboutPage } from './AboutPage'
import { reactions } from './reaction'

afterEach(cleanup)

/** The factors a pixel can add: 1, cos(pi x), sin(pi x). */
const waves = (x: number) => [1, Math.cos(Math.PI * x), Math.sin(Math.PI * x)]
const PLACES = [0, 0.5, 1]
/** Values at brightness 0, 1/2 and 1 -> the weights of the three waves through them. */
const weights = ([black, grey, white]: number[]) => [(black + white) / 2, (black - white) / 2, grey - (black + white) / 2]

/** The weights of the 81 products, from the outputs at the 81 patches made of black, grey and white. */
function products(output: (patch: number[]) => number, patch: number[] = []): number[] {
  if (patch.length === 4) return [output(patch)]
  const [black, grey, white] = PLACES.map((x) => products(output, [...patch, x]))
  const parts = black.map((_, i) => weights([black[i], grey[i], white[i]]))
  return [0, 1, 2].flatMap((k) => parts.map((p) => p[k]))
}
const predict = (w: number[], patch: number[]) =>
  patch.reduceRight((ways, x) => waves(x).flatMap((f) => ways.map((v) => f * v)), [1]).reduce((sum, v, i) => sum + v * w[i], 0)

const PATCHES = [
  [0.13, 0.82, 0.41, 0.67],
  [0.94, 0.07, 0.58, 0.26],
]

test.each<[Entangler, number]>([
  ['ring', 1],
  ['all', 4],
])('an output is a weighted sum of 81 products of waves (%s, depth %i)', (links, depth) => {
  const [spec] = circuitSpecs(3, 1, depth, links)
  for (let qubit = 0; qubit < 4; qubit++) {
    const w = products((patch) => expvals(spec, patch)[qubit])
    expect(w).toHaveLength(81)
    for (const patch of PATCHES) expect(predict(w, patch)).toBeCloseTo(expvals(spec, patch)[qubit], 10)
  }
})

test('without links an output is a cos(pi x) + b sin(pi x) of one pixel', () => {
  const [spec] = circuitSpecs(3, 1, 4, 'none')
  for (let qubit = 0; qubit < 4; qubit++) {
    const at = (x: number, rest: number) => expvals(spec, [0, 1, 2, 3].map((q) => (q === qubit ? x : rest)))[qubit]
    for (const x of [0.13, 0.82]) {
      expect(at(x, 0.9)).toBeCloseTo(at(x, 0.2), 10)
      expect(at(x, 0.9)).toBeCloseTo(at(0, 0) * Math.cos(Math.PI * x) + at(0.5, 0) * Math.sin(Math.PI * x), 10)
    }
  }
})

test('in the figure both random filters react to the pixel, and not in a straight line', () => {
  const { c_random, q_random } = reactions()
  for (const line of [c_random, q_random]) {
    expect(Math.max(...line) - Math.min(...line)).toBeGreaterThan(0.5)
    const last = line.length - 1
    const fromStraight = line.map((v, i) => Math.abs(v - line[0] - ((line[last] - line[0]) * i) / last))
    expect(Math.max(...fromStraight)).toBeGreaterThan(0.05)
  }
})

test('the numbers of runs and settings match the experiments', () => {
  render(
    <MemoryRouter>
      <AboutPage />
    </MemoryRouter>,
  )
  expect(N_RUNS).toBe(845)
  expect(N_SETTINGS).toBe(6) // "the best of six settings"
  expect(screen.getByText(/845 runs behind/).textContent).toContain('and 120 more to choose the settings')
})
