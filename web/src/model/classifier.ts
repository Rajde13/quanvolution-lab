/**
 * Runs the exported classifiers: a filter's features go through conv 3x3 -> ReLU -> 2x2 max-pool -> dense -> ReLU ->
 * dense, the `cnn` head of `src/quanvlab/heads.py`. The weights are read straight from the ONNX files, so the page
 * needs no general-purpose ONNX runtime for seven small layers.
 */
import { quanvolve, type QuanvOptions } from '../quantum/sim'
import { parseSpec } from '../quantum/spec'
import { cosFeatures, rawFeatures, reluFeatures, type PatchWeights } from './classical'

export type Frontend = 'raw' | 'c_random' | 'c_learned' | 'q_random' | 'q_trainable'
export interface ManifestEntry {
  dataset: string
  frontend: Frontend
  file: string
  channels: number
  params: { w?: number[][]; b?: number[]; specs?: unknown[] }
}

type Weights = Map<string, { dims: number[]; data: Float32Array }>

const GRID = 14
const HALF = GRID / 2
const MAPS = 16
const HIDDEN = 64
const CLASSES = 10

/** The fields of one protobuf message: a number, or the bytes of a nested value. */
function* fields(bytes: Uint8Array): Generator<[field: number, value: number | Uint8Array]> {
  let at = 0
  const varint = () => {
    let value = 0
    for (let scale = 1; ; scale *= 128) {
      const byte = bytes[at++]
      if (byte === undefined) throw new Error('model file ends too early')
      value += (byte & 127) * scale
      if (byte < 128) return value
    }
  }
  const take = (length: number) => {
    if (at + length > bytes.length) throw new Error('model file ends too early')
    return bytes.subarray(at, (at += length))
  }
  while (at < bytes.length) {
    const tag = varint()
    const wire = tag % 8
    const field = (tag - wire) / 8
    if (wire === 0) yield [field, varint()]
    else if (wire === 2) yield [field, take(varint())]
    else if (wire === 1 || wire === 5) take(wire === 1 ? 8 : 4)
    else throw new Error('not an ONNX file')
  }
}

/** The named float tensors stored in an ONNX file (ModelProto.graph.initializer). */
export function readWeights(file: ArrayBuffer): Weights {
  const weights: Weights = new Map()
  for (const [f, graph] of fields(new Uint8Array(file))) {
    if (f !== 7 || typeof graph === 'number') continue
    for (const [g, tensor] of fields(graph)) {
      if (g !== 5 || typeof tensor === 'number') continue
      const dims: number[] = []
      let name = ''
      let data = new Float32Array()
      for (const [t, value] of fields(tensor)) {
        if (t === 1 && typeof value === 'number') dims.push(value)
        else if (t === 8 && typeof value !== 'number') name = new TextDecoder().decode(value)
        else if (t === 9 && typeof value !== 'number') data = new Float32Array(value.slice().buffer)
      }
      weights.set(name, { dims, data })
    }
  }
  return weights
}

/** The head as a function from `[channels, 14, 14]` features to ten scores. */
export function buildHead(weights: Weights, channels: number): (features: ArrayLike<number>) => Float64Array {
  const get = (name: string, ...dims: number[]) => {
    const w = weights.get(name)
    if (!w || w.dims.join() !== dims.join() || w.data.length !== dims.reduce((a, b) => a * b))
      throw new Error(`weights ${name} are missing or have an unexpected shape`)
    return w.data
  }
  const kernel = get('0.weight', MAPS, channels, 3, 3)
  const kernelBias = get('0.bias', MAPS)
  const layers = [
    { w: get('4.weight', HIDDEN, MAPS * HALF * HALF), b: get('4.bias', HIDDEN) },
    { w: get('6.weight', CLASSES, HIDDEN), b: get('6.bias', CLASSES) },
  ]

  return (features) => {
    // convolution and pooling together: each pooled cell keeps the largest of its four outputs, or 0 (the ReLU)
    const pooled = new Float64Array(MAPS * HALF * HALF)
    for (let m = 0; m < MAPS; m++) {
      for (let r = 0; r < GRID; r++) {
        for (let c = 0; c < GRID; c++) {
          let sum = kernelBias[m]
          for (let k = 0; k < channels; k++) {
            for (let i = Math.max(0, 1 - r); i < Math.min(3, GRID + 1 - r); i++) {
              for (let j = Math.max(0, 1 - c); j < Math.min(3, GRID + 1 - c); j++) {
                sum += kernel[((m * channels + k) * 3 + i) * 3 + j] * features[(k * GRID + r + i - 1) * GRID + c + j - 1]
              }
            }
          }
          const cell = (m * HALF + (r >> 1)) * HALF + (c >> 1)
          if (sum > pooled[cell]) pooled[cell] = sum
        }
      }
    }
    let values = pooled
    layers.forEach(({ w, b }, layer) => {
      const inputs = values
      values = Float64Array.from(b, (bias, o) => {
        let sum = bias
        for (let i = 0; i < inputs.length; i++) sum += w[o * inputs.length + i] * inputs[i]
        return layer === 0 ? Math.max(0, sum) : sum
      })
    })
    return values
  }
}

/** Scores as probabilities that add up to 1. */
export function softmax(scores: ArrayLike<number>): number[] {
  const top = Math.max(...Array.from(scores))
  const e = Array.from(scores, (s) => Math.exp(s - top))
  const total = e.reduce((a, b) => a + b)
  return e.map((v) => v / total)
}

/** One front-end's features of a 28 x 28 image; `options` (finite measurements) only affects the quantum ones. */
export function buildFeatures({ frontend, params }: ManifestEntry) {
  if (frontend === 'raw') return (image: ArrayLike<number>) => rawFeatures(image)
  if (frontend === 'q_random' || frontend === 'q_trainable') {
    const specs = params.specs!.map(parseSpec)
    return (image: ArrayLike<number>, options?: QuanvOptions) => quanvolve(image, specs, options)
  }
  const layer = { w: params.w!, b: params.b! } satisfies PatchWeights
  const apply = frontend === 'c_random' ? cosFeatures : reluFeatures
  return (image: ArrayLike<number>) => apply(image, layer)
}

export interface Classifier {
  frontend: Frontend
  /** Probabilities of the ten classes. */
  classify: (image: ArrayLike<number>, options?: QuanvOptions) => number[]
}

export function buildClassifier(entry: ManifestEntry, file: ArrayBuffer): Classifier {
  const features = buildFeatures(entry)
  const head = buildHead(readWeights(file), entry.channels)
  return { frontend: entry.frontend, classify: (image, options) => softmax(head(features(image, options))) }
}
