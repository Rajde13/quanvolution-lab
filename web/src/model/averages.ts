import e1 from '../../../results/e1.json'
import type { Frontend } from './classifier'
import type { Dataset } from './samples'

/** Experiment 1: test accuracy with the small CNN on the full training set, averaged over five seeds. */
export function averageAccuracy(dataset: Dataset, frontend: Frontend): number {
  return e1.rows.find(({ key }) => key[0] === dataset && key[1] === 'cnn' && key[2] === frontend)!.mean
}
