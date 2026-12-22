/** What the 3D view shows at any point of the walk, including halfway through a gate. */
import { applyPart, blochVectors, cloneState, encode, runSteps, type State } from '../../quantum/sim'
import type { CircuitSpec } from '../../quantum/spec'
import type { Camera, Frame, Mark, Vec } from '../../scene/scene'

const AXES = { RX: [1, 0, 0], RY: [0, 1, 0], RZ: [0, 0, 1] }
const QUBITS = [0, 1, 2, 3]
const PATH_POINTS = 10

/** One view per stage: the image with the qubits, the qubits alone, the qubits with the outputs. */
const VIEWS: Record<'encode' | 'entangle' | 'measure', Camera> = {
  encode: { target: [-0.5, 9.5, -2], reach: 22, turn: 0.4, tip: 0.6 },
  entangle: { target: [0.5, 0.5, 1], reach: 14.5, turn: 0.42, tip: 0.56 },
  measure: { target: [1.2, -8.5, 3], reach: 24, turn: 0.4, tip: 0.66 },
}

export const ease = (t: number) => {
  const x = Math.min(1, Math.max(0, t))
  return x * x * (3 - 2 * x)
}

/**
 * The state at `pos`: -1 is four untouched qubits, 0 the encoded pixels, k the state after k gates, and anything
 * in between is that far through the next one.
 */
export function stateAt(spec: CircuitSpec, patch: ArrayLike<number>, pos: number): State {
  if (pos <= 0) return encode(Array.from(patch, (x) => x * ease(pos + 1)))
  const done = Math.min(spec.ops.length, Math.floor(pos))
  const state = cloneState(runSteps(spec, patch)[done])
  if (done < spec.ops.length && pos > done) applyPart(state, spec.ops[done], ease(pos - done))
  return state
}

/** The lines inside the spheres: what the current step turns about, and the path the arrow took. */
function marksAt(spec: CircuitSpec, patch: ArrayLike<number>, pos: number): Mark[] {
  const step = Math.ceil(pos)
  const op = step > 0 ? spec.ops[step - 1] : undefined
  if (step > spec.ops.length) {
    // measuring keeps only the height of each arrow
    return blochVectors(stateAt(spec, patch, pos)).map(([x, y, z], qubit) => {
      const left = 1 - ease(pos - spec.ops.length)
      return { qubit, look: 'path', points: [[x, y, z], [x * left, y * left, z]] } // prettier-ignore
    })
  }
  const moved = op ? op.wires : QUBITS
  const steps = Array.from({ length: PATH_POINTS }, (_, i) =>
    // even steps in the turned angle, not in time
    blochVectors(partOf(spec, patch, step, (ease(pos - step + 1) * i) / (PATH_POINTS - 1))),
  )
  const paths = moved.map((qubit): Mark => ({ qubit, look: 'path', points: steps.map((s) => s[qubit]) }))
  if (op?.gate === 'CNOT') return paths
  const axis = AXES[op ? (op.gate as keyof typeof AXES) : 'RY']
  const ends = [-1.2, 1.2].map((k) => axis.map((v) => v * k))
  return [...moved.map((qubit): Mark => ({ qubit, look: 'axis', points: ends })), ...paths]
}

/** Like `stateAt`, with the share `t` of the step given directly. */
function partOf(spec: CircuitSpec, patch: ArrayLike<number>, step: number, t: number): State {
  if (step <= 0) return encode(Array.from(patch, (x) => x * t))
  const state = cloneState(runSteps(spec, patch)[step - 1])
  applyPart(state, spec.ops[step - 1], t)
  return state
}

const mix = (parts: [Camera, number][]): Camera => {
  const sum = (pick: (c: Camera) => number) => parts.reduce((total, [c, weight]) => total + weight * pick(c), 0)
  return {
    target: [0, 1, 2].map((k) => sum((c) => c.target[k])) as Vec,
    reach: sum((c) => c.reach),
    turn: sum((c) => c.turn),
    tip: sum((c) => c.tip),
  }
}

export interface Shown {
  image: ArrayLike<number>
  /** The heights the outputs reach once they are measured. */
  outputs: ArrayLike<number>
  /** The four pixels, top-left, top-right, bottom-left, bottom-right. */
  patch: ArrayLike<number>
}

/** `rushing`: on the way to a step further off, so the gates in between are not pointed out one by one. */
export function walkFrame(spec: CircuitSpec, shown: Shown, cell: number, pos: number, rushing = false): Frame {
  const n = spec.ops.length
  const step = Math.ceil(pos)
  const op = !rushing && step > 0 && step <= n ? spec.ops[step - 1] : undefined
  const measured = ease(pos - n)
  const started = ease(pos)
  const part = ease(pos - step + 1)
  return {
    image: shown.image,
    outputs: Array.from(shown.outputs, (v) => v * measured),
    cell,
    arrows: blochVectors(stateAt(spec, shown.patch, pos)),
    inbound: ease(pos + 1) * (1 - 0.65 * started),
    outbound: measured,
    glow: QUBITS.map((q) => (op ? (op.wires.includes(q) ? part : 0) : 0.5)),
    marks: rushing ? [] : marksAt(spec, shown.patch, pos),
    link: op?.gate === 'CNOT' ? { from: op.wires[0], to: op.wires[1], strength: part } : undefined,
    seconds: pos,
    camera: mix([
      [VIEWS.encode, 1 - started],
      [VIEWS.entangle, started - measured],
      [VIEWS.measure, measured],
    ]),
    wide: { shift: [0.32, 0], room: [0.62, 0.96] },
    narrow: { shift: [-0.12, 0], room: [0.74, 1] },
  }
}
