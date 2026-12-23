/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import fashion from './__fixtures__/parity-fashion.json'
import mnist from './__fixtures__/parity-mnist.json'
import { buildClassifier, buildFeatures, buildHead, readWeights, softmax, type ManifestEntry } from './classifier'
import { centreDigit } from './preprocess'

const folder = new URL('../../public/models/', import.meta.url)
const file = (name: string) => new Uint8Array(readFileSync(new URL(name, folder))).buffer
const { models } = JSON.parse(readFileSync(new URL('manifest.json', folder), 'utf8')) as { models: ManifestEntry[] }
const parity = { mnist, fashion } as Record<string, typeof mnist>
const best = (p: number[]) => p.indexOf(Math.max(...p))

describe.each(models.map((m) => [`${m.dataset} ${m.frontend}`, m] as const))('%s', (_, model) => {
  const expected = parity[model.dataset]
  const images = expected.images.map((pixels) => pixels.map((v) => v / 255))

  it('gives the features and scores that Python gives', () => {
    const features = buildFeatures(model)
    const head = buildHead(readWeights(file(model.file)), model.channels)
    expected.features[model.frontend].forEach((v, i) => expect(Math.abs(features(images[0])[i] - v)).toBeLessThan(1e-5))
    images.forEach((image, n) => {
      const scores = head(features(image))
      expected.logits[model.frontend][n].forEach((v, k) => expect(Math.abs(scores[k] - v)).toBeLessThan(expected.atol))
    })
  })
})

it('probabilities add up to 1, even for huge scores', () => {
  const p = softmax([1000, 999, -1000])
  expect(p.reduce((a, b) => a + b)).toBeCloseTo(1, 12)
  expect(p[0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 12)
})

it('refuses a damaged or different file', () => {
  const whole = file(models[0].file)
  expect(() => buildClassifier(models[0], whole.slice(0, 5000))).toThrow()
  expect(() => buildClassifier({ ...models[0], channels: 8 }, whole)).toThrow(/unexpected shape/)
})

describe('placing a drawing like the training digits', () => {
  const digits = mnist.images.map((pixels) => Float32Array.from(pixels, (v) => v / 255))
  const centre = (image: Float32Array) => {
    const total = image.reduce((a, b) => a + b)
    return [
      image.reduce((sum, v, i) => sum + v * ((i % 28) + 0.5), 0) / total,
      image.reduce((sum, v, i) => sum + v * (Math.floor(i / 28) + 0.5), 0) / total,
    ]
  }

  it('puts a small digit in a corner back where the models expect it', () => {
    // each digit at half its size, in the top-left corner
    const raw = buildClassifier(models[0], file(models[0].file))
    let [found, lost] = [0, 0]
    digits.forEach((digit, n) => {
      const small = new Float32Array(784)
      for (let r = 0; r < 14; r++) for (let c = 0; c < 14; c++) small[r * 28 + c] = digit[2 * r * 28 + 2 * c]
      const placed = centreDigit(small)
      centre(placed).forEach((v) => expect(Math.abs(v - 14)).toBeLessThan(0.6))
      if (best(raw.classify(placed)) === mnist.labels[n]) found++
      if (best(raw.classify(small)) === mnist.labels[n]) lost++
    })
    expect(found).toBeGreaterThanOrEqual(16)
    expect(lost).toBeLessThan(found)
  })

  it('hardly touches a digit that is already in place, and leaves an empty pad empty', () => {
    const raw = buildClassifier(models[0], file(models[0].file))
    const same = digits.filter((d) => best(raw.classify(centreDigit(d))) === best(raw.classify(d)))
    expect(same.length).toBeGreaterThanOrEqual(19)
    expect(Math.max(...centreDigit(new Float32Array(784)))).toBe(0)
  })
})
