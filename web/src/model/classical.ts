/** The classical front-ends; layouts match `src/quanvlab/frontends.py`. */
import { mulberry32 } from '../quantum/rng'
import { N_QUBITS } from '../quantum/spec'

export interface PatchWeights {
  /** One row of four weights per output channel. */
  w: number[][]
  b: number[]
}

/**
 * Random weights from the same distributions as Python's `CRandom`: w in [-pi, pi), b in [0, 2 pi).
 * The numbers differ from Python's for the same seed; trained models ship their own weights.
 */
export function randomCosParams(seed: number, nFilters: number): PatchWeights {
  const rng = mulberry32(seed)
  const channels = N_QUBITS * nFilters
  const w = Array.from({ length: channels }, () => Array.from({ length: 4 }, () => (2 * rng() - 1) * Math.PI))
  return { w, b: Array.from({ length: channels }, () => 2 * rng() * Math.PI) }
}

/** Apply `f(channel, patch)` to every 2x2 patch; output is channel-major `[channels, side/2, side/2]`. */
function mapPatches(
  image: ArrayLike<number>,
  channels: number,
  f: (channel: number, patch: Float64Array) => number,
): Float64Array {
  const side = Math.round(Math.sqrt(image.length))
  if (side * side !== image.length || side % 2) throw new Error('image must be square with an even side')
  const g = side / 2
  const out = new Float64Array(channels * g * g)
  const patch = new Float64Array(4)
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const top = 2 * r * side + 2 * c
      patch[0] = image[top]
      patch[1] = image[top + 1]
      patch[2] = image[top + side]
      patch[3] = image[top + side + 1]
      for (let k = 0; k < channels; k++) out[k * g * g + r * g + c] = f(k, patch)
    }
  }
  return out
}

/** The pixels themselves, sorted into four half-size pictures. */
export const rawFeatures = (image: ArrayLike<number>) => mapPatches(image, 4, (k, p) => p[k])

const weighted = ({ w, b }: PatchWeights, k: number, p: Float64Array) =>
  w[k][0] * p[0] + w[k][1] * p[1] + w[k][2] * p[2] + w[k][3] * p[3] + b[k]

/** cos(w . patch + b) for every channel. */
export const cosFeatures = (image: ArrayLike<number>, params: PatchWeights) =>
  mapPatches(image, params.b.length, (k, p) => Math.cos(weighted(params, k, p)))

/** max(0, w . patch + b) for every channel: a learned 2x2 convolution with stride 2. */
export const reluFeatures = (image: ArrayLike<number>, params: PatchWeights) =>
  mapPatches(image, params.b.length, (k, p) => Math.max(0, weighted(params, k, p)))
