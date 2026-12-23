/** The five experiments, as summarised by `python -m quanvlab.runner aggregate`. Accuracies are in percent here. */
import e1 from '../../../results/e1.json'
import e2 from '../../../results/e2.json'
import e3 from '../../../results/e3.json'
import e4 from '../../../results/e4.json'
import e5 from '../../../results/e5.json'
import tune from '../../../results/tune.json'
import { parseSpec, type CircuitSpec } from '../quantum/spec'
import type { Frontend } from './classifier'
import type { Dataset } from './samples'

/** An average over five runs with its 95% interval, in percent or percentage points. */
export interface Estimate {
  mean: number
  lo: number
  hi: number
}
export type Head = 'cnn' | 'linear'
export const FRONTENDS: Frontend[] = ['raw', 'c_random', 'c_learned', 'q_random', 'q_trainable']
export const N_RUNS = [e1, e2, e3, e4, e5].reduce((sum, e) => sum + e.n_runs, 0)
/** Runs that only chose each filter's settings, and the number of settings tried for each. */
export const N_TUNING_RUNS = tune.n_runs
export const N_SETTINGS = tune.n_runs / tune.best.length

const percent = ({ mean, lo, hi }: Estimate): Estimate => ({ mean: 100 * mean, lo: 100 * lo, hi: 100 * hi })

function find<T extends Estimate>(rows: T[], match: (row: T) => boolean): Estimate {
  const row = rows.find(match)
  if (!row) throw new Error('no such result')
  return percent(row)
}

const isKey = (...wanted: (string | number)[]) => (row: { key: (string | number)[] }) => row.key.join() === wanted.join()

/** Experiment 1: test accuracy with all training pictures. */
export const accuracy = (dataset: Dataset, head: Head, frontend: Frontend) =>
  find(e1.rows, isKey(dataset, head, frontend))

/** Experiment 1: the first front-end minus the second, run by run. */
export const difference = (dataset: Dataset, head: Head, a: Frontend, b: Frontend) =>
  find(e1.comparisons, (c) => c.dataset === dataset && c.head === head && c.a === a && c.b === b)

/** Experiment 2: circuits with linked qubits minus those without, averaged over 1, 2, 4 and 8 layers. */
export const linking = (dataset: Dataset, filters: number, entangler: 'ring' | 'all') =>
  find(e2.comparisons, (c) => c.dataset === dataset && c.n_filters === filters && c.a === entangler)

/** Experiment 2: circuits without links minus as many random classical filters. */
export const unlinked = (dataset: Dataset, filters: number) =>
  find(e2.comparisons, (c) => c.dataset === dataset && c.n_filters === filters && c.b === 'c_random')

/** Experiment 3: the learned circuit minus another front-end, with the linear classifier. */
export const training = (dataset: Dataset, versus: 'q_random' | 'c_learned') =>
  find(e3.comparisons, (c) => c.dataset === dataset && c.b === versus)

/**
 * Experiment 3: the best validation accuracy so far after each pass, averaged over the runs. A run that stopped early
 * keeps its best weights, so its value carries on.
 */
export function learningCurve(dataset: Dataset, frontend: Frontend, passes: number): number[] {
  const runs = e3.curves.filter((c) => c.dataset === dataset && c.frontend === frontend)
  return Array.from({ length: passes }, (_, i) => {
    const best = runs.map((r) => Math.max(...r.curve.filter(([epoch]) => epoch <= i + 1).map(([, value]) => value)))
    return (100 * best.reduce((a, b) => a + b)) / runs.length
  })
}

/** Experiment 3: the circuit that the run with this seed ended up with. */
export const trainedCircuit = (dataset: Dataset, seed: number): CircuitSpec =>
  parseSpec(e3.trained_specs.find((t) => t.dataset === dataset && t.seed === seed)!.specs[0])

/** Experiment 4 (digits only): accuracy under noise, by what the classifier was trained on. */
export const underNoise = (trainedOn: string, gateError: number, shots?: number) =>
  find(e4.rows, isKey(trainedOn, `p=${gateError},r=0,shots=${shots ?? 'inf'}`))

/** Experiment 5: test accuracy by number of training pictures. */
export const SIZES = [100, 300, 1000, 3000, 10000, 54000]
export const accuracyAt = (size: number, dataset: Dataset, frontend: Frontend) =>
  find(e5.rows, isKey(dataset, frontend, size))
export const gapAt = (size: number, dataset: Dataset, a: Frontend, b: Frontend) =>
  find(e5.comparisons, (c) => c.dataset === dataset && c.n_train === size && c.a === a && c.b === b)
