// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, test } from 'vitest'
import {
  FRONTENDS,
  SIZES,
  accuracy,
  difference,
  gapAt,
  learningCurve,
  linking,
  trainedCircuit,
  training,
  underNoise,
  unlinked,
  type Estimate,
} from '../../model/results'
import type { Dataset } from '../../model/samples'
import { circuitSpecs } from '../../quantum/spec'
import { ResultsPage } from './ResultsPage'

afterEach(cleanup)

const below = (e: Estimate) => e.hi < 0
const unclear = (e: Estimate) => e.lo < 0 && e.hi > 0
const top = (d: Dataset, head: 'cnn' | 'linear') =>
  FRONTENDS.reduce((a, b) => (accuracy(d, head, b).mean > accuracy(d, head, a).mean ? b : a))

/** Every sentence on Results and Home that says who won, checked against the runs. */
describe.each(['mnist', 'fashion'] as const)('what the page says holds for %s', (d) => {
  test('the quantum filters never came out on top', () => {
    expect(top(d, 'cnn')).toBe('raw')
    expect(top(d, 'linear')).toBe('c_learned')
    expect(below(difference(d, 'cnn', 'q_random', 'raw'))).toBe(true)
    expect(difference(d, 'cnn', 'q_random', 'c_random').mean).toBeLessThan(0)
    expect(unclear(difference(d, 'cnn', 'q_random', 'c_random'))).toBe(true)
    expect(below(difference(d, 'cnn', 'q_trainable', 'c_learned'))).toBe(true)
    for (const f of ['c_learned', 'q_trainable'] as const)
      expect(accuracy(d, 'linear', f).mean).toBeGreaterThan(accuracy(d, 'linear', 'raw').mean)
  })

  test('fewer training pictures did not help them', () => {
    for (const size of SIZES) {
      expect(below(gapAt(size, d, 'q_random', 'raw'))).toBe(true)
      expect(below(gapAt(size, d, 'q_trainable', 'raw'))).toBe(true)
      expect(unclear(gapAt(size, d, 'q_random', 'c_random'))).toBe(true)
    }
  })

  test('linking hurt with one filter and made no visible difference with four', () => {
    for (const links of ['ring', 'all'] as const) {
      expect(below(linking(d, 1, links))).toBe(true)
      expect(unclear(linking(d, 4, links))).toBe(true)
    }
  })

  test('training raised the average, but a learned classical filter scored higher', () => {
    expect(training(d, 'q_random').mean).toBeGreaterThan(0)
    expect(unclear(training(d, 'q_random'))).toBe(d === 'mnist') // "on digits by too little to be sure"
    expect(training(d, 'c_learned').mean).toBeLessThan(0)
  })

  test('the circuit shown before training is the one the run started from', () => {
    const gates = (spec: { ops: { gate: string; wires: number[] }[] }) => spec.ops.map((o) => [o.gate, ...o.wires])
    expect(gates(trainedCircuit(d, 0))).toEqual(gates(circuitSpecs(0, 1, 1, 'ring')[0]))
  })

  test('learning curves never fall', () => {
    const curve = learningCurve(d, 'q_trainable', 30)
    expect(curve).toHaveLength(30)
    curve.forEach((v, i) => expect(v).toBeGreaterThanOrEqual(curve[Math.max(0, i - 1)]))
  })
})

test('circuits without links beat a random classical filter only on clothes, with one filter', () => {
  const wins = (['mnist', 'fashion'] as const).flatMap((d) => [1, 2, 4].filter((n) => unlinked(d, n).lo > 0).map((n) => [d, n]))
  expect(wins).toEqual([['fashion', 1]])
})

test('64 measurements cost less than a point, and 16 with 5% gate errors break the classifier', () => {
  const clean = 'p=0,r=0,shots=inf'
  expect(underNoise(clean, 0).mean - underNoise(clean, 0, 64).mean).toBeLessThan(1)
  const worst = underNoise(clean, 0.05, 16).mean
  expect(worst).toBeLessThan(60)
  const helped = underNoise('p=0.01,r=0,shots=inf', 0.05, 16).mean - worst
  expect(helped).toBeGreaterThan(4)
  expect(helped).toBeLessThan((underNoise(clean, 0).mean - worst) / 2) // "not most of them"
})

const plots = () => screen.getAllByRole('figure')

test('the switches change the numbers they belong to', async () => {
  const user = userEvent.setup()
  render(<ResultsPage />)
  const first = () => within(plots()[0]).getAllByRole('listitem')[0].textContent
  expect(first()).toBe('Raw pixels98.7% 98.6 to 98.7')
  await user.click(screen.getByRole('radio', { name: 'Clothes' }))
  expect(first()).toBe('Raw pixels90.1% 89.6 to 90.6')
  const others = plots().slice(2).map((p) => p.innerHTML)
  await user.click(screen.getByRole('radio', { name: 'Single layer' }))
  expect(first()).toBe('Raw pixels84.3% 84.0 to 84.6')
  expect(plots().slice(2).map((p) => p.innerHTML)).toEqual(others)
  const noise = plots().at(-1)!.innerHTML
  await user.selectOptions(screen.getByLabelText('Noise during training'), '1% gate errors')
  expect(plots().at(-1)!.innerHTML).not.toBe(noise)
})

test('pointing at a line chart reads out every line there; the table has the intervals', () => {
  render(<ResultsPage />)
  const chart = plots()[2]
  const area = chart.querySelector('polyline')!.closest('div')!
  area.getBoundingClientRect = () => ({ left: 0, width: 100 }) as DOMRect
  fireEvent.pointerMove(area, { clientX: 98 })
  expect(within(area).getByText('54,000 pictures')).toBeTruthy()
  expect(area.textContent).toContain('−1.2 Quantum random filter')
  fireEvent.pointerLeave(area)
  expect(within(area).queryByText('54,000 pictures')).toBeNull()
  const row = [...chart.querySelectorAll('tbody tr')].at(-1)!
  expect(row.textContent).toContain('−1.2−1.5 to −1.0')
})
