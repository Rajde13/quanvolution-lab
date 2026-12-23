import type { Dataset } from '../model/samples'
import type { Entangler } from '../quantum/spec'

/** Fixed decimals with a real minus sign and no "-0.00". */
export function num(value: number, digits = 2): string {
  const s = value.toFixed(digits)
  return Number(s) === 0 ? (0).toFixed(digits) : s.replace('-', '−')
}

/** An angle in radians as a multiple of pi, e.g. 1.5708 -> "0.50π". */
export const piAngle = (radians: number) => `${num(radians / Math.PI)}π`

export const PIXEL_NAMES = ['top-left', 'top-right', 'bottom-left', 'bottom-right'] as const

/** A patch by its place among the 14 x 14, counted from the top-left. */
export const place = (cell: number) => `row ${Math.floor(cell / 14) + 1}, column ${(cell % 14) + 1}`

/** The entangler setting in the visitor's words. */
export const ENTANGLER_OPTIONS: { value: Entangler; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'ring', label: 'Ring' },
  { value: 'all', label: 'All pairs' },
]

/** The settings of a measurements slider; undefined means exact averages. */
export const SHOTS = [16, 64, 256, 1024, undefined]
export const shotsText = (shots?: number) => (shots ? shots.toLocaleString('en') : 'Exact')

/** The five filters by the names the site gives them, and the kind that decides their colour. */
export const FILTERS = {
  raw: { name: 'Raw pixels', kind: 'raw' },
  c_random: { name: 'Classical random filter', kind: 'classical' },
  c_learned: { name: 'Classical learned filter', kind: 'classical' },
  q_random: { name: 'Quantum random filter', kind: 'quantum' },
  q_trainable: { name: 'Quantum learned filter', kind: 'quantum' },
} as const

export const DATASET_OPTIONS: { value: Dataset; label: string }[] = [
  { value: 'mnist', label: 'Digits' },
  { value: 'fashion', label: 'Clothes' },
]

export const layers = (depth: number) => (depth === 1 ? '1 layer' : `${depth} layers`)
