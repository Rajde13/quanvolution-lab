import { cosFeatures, randomCosParams } from '../../model/classical'
import { expvals } from '../../quantum/sim'
import { circuitSpecs } from '../../quantum/spec'

/** Settings of the figure: the seed of both random filters, the output shown and the three pixels that stay put. */
const SEED = 1
const OUTPUT = 1
const REST = [0.35, 0.1, 0.7]

export const BRIGHTNESS = Array.from({ length: 21 }, (_, i) => i / 20)

/** One output of each filter while the top-left pixel goes from black to white. */
export function reactions() {
  const [spec] = circuitSpecs(SEED, 1, 1, 'ring')
  const weights = randomCosParams(SEED, 1)
  return {
    raw: BRIGHTNESS,
    c_random: BRIGHTNESS.map((x) => cosFeatures([x, ...REST], weights)[OUTPUT]),
    q_random: BRIGHTNESS.map((x) => expvals(spec, [x, ...REST])[OUTPUT]),
  }
}
