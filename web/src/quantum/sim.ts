/**
 * 4-qubit statevector simulator for the browser (float64), applied one gate at a time.
 * Must agree with `src/quanvlab/sim_torch.py`; `sim.test.ts` checks it against golden vectors from Python.
 */
import { DIM, N_QUBITS, type CircuitSpec, type Op } from './spec'

export interface State {
  re: Float64Array
  im: Float64Array
}

const bit = (idx: number, wire: number) => (idx >> (N_QUBITS - 1 - wire)) & 1
const mask = (wire: number) => 1 << (N_QUBITS - 1 - wire)

export function cloneState(s: State): State {
  return { re: s.re.slice(), im: s.im.slice() }
}

/** Product state with RY(pi * x_w)|0> on each wire; `patch` is 4 pixels in [0, 1]. */
export function encode(patch: ArrayLike<number>): State {
  if (patch.length !== N_QUBITS) throw new Error('a patch has 4 pixels')
  const q = Array.from({ length: N_QUBITS }, (_, w) => {
    const half = patch[w] * (Math.PI / 2)
    return [Math.cos(half), Math.sin(half)]
  })
  const re = new Float64Array(DIM)
  for (let idx = 0; idx < DIM; idx++) {
    let a = 1
    for (let w = 0; w < N_QUBITS; w++) a *= q[w][bit(idx, w)]
    re[idx] = a
  }
  return { re, im: new Float64Array(DIM) }
}

/** 2x2 complex matrix [[a, b], [c, d]] as [aRe, aIm, bRe, bIm, cRe, cIm, dRe, dIm]. */
export function rotationMatrix(gate: Op['gate'], theta: number): number[] {
  const c = Math.cos(theta / 2)
  const s = Math.sin(theta / 2)
  switch (gate) {
    case 'RX':
      return [c, 0, 0, -s, 0, -s, c, 0]
    case 'RY':
      return [c, 0, -s, 0, s, 0, c, 0]
    case 'RZ':
      return [c, -s, 0, 0, 0, 0, c, s]
    default:
      throw new Error(`not a rotation: ${gate}`)
  }
}

/** Apply one op in place. */
export function applyOp(state: State, op: Op): void {
  const { re, im } = state
  if (op.gate === 'CNOT') {
    const [control, target] = op.wires
    const tm = mask(target)
    for (let idx = 0; idx < DIM; idx++) {
      if (bit(idx, control) === 1 && bit(idx, target) === 0) {
        const j = idx | tm
        const r = re[idx]
        const i = im[idx]
        re[idx] = re[j]
        im[idx] = im[j]
        re[j] = r
        im[j] = i
      }
    }
    return
  }
  const [aR, aI, bR, bI, cR, cI, dR, dI] = rotationMatrix(op.gate, op.param as number)
  const m = mask(op.wires[0])
  for (let i0 = 0; i0 < DIM; i0++) {
    if (i0 & m) continue
    const i1 = i0 | m
    const xR = re[i0]
    const xI = im[i0]
    const yR = re[i1]
    const yI = im[i1]
    re[i0] = aR * xR - aI * xI + bR * yR - bI * yI
    im[i0] = aR * xI + aI * xR + bR * yI + bI * yR
    re[i1] = cR * xR - cI * xI + dR * yR - dI * yI
    im[i1] = cR * xI + cI * xR + dR * yI + dI * yR
  }
}

/** States after the encoding and after every op (length ops + 1): drives the step-by-step view. */
export function runSteps(spec: CircuitSpec, patch: ArrayLike<number>): State[] {
  const state = encode(patch)
  const states = [cloneState(state)]
  for (const op of spec.ops) {
    applyOp(state, op)
    states.push(cloneState(state))
  }
  return states
}

export function run(spec: CircuitSpec, patch: ArrayLike<number>): State {
  const state = encode(patch)
  for (const op of spec.ops) applyOp(state, op)
  return state
}

export function probabilities(state: State): Float64Array {
  const p = new Float64Array(DIM)
  for (let i = 0; i < DIM; i++) p[i] = state.re[i] ** 2 + state.im[i] ** 2
  return p
}

/** <Z_w> for each wire from basis-state probabilities. */
export function expvalsFromProbs(p: ArrayLike<number>): Float64Array {
  const out = new Float64Array(N_QUBITS)
  for (let idx = 0; idx < DIM; idx++)
    for (let w = 0; w < N_QUBITS; w++) out[w] += bit(idx, w) ? -p[idx] : p[idx]
  return out
}

export function expvals(spec: CircuitSpec, patch: ArrayLike<number>): Float64Array {
  return expvalsFromProbs(probabilities(run(spec, patch)))
}

/** Meyer-Wallach entanglement Q of a pure state: 0 for product states, up to 1. */
export function meyerWallach(state: State): number {
  let purity = 0
  for (let k = 0; k < N_QUBITS; k++) {
    // reduced density matrix of qubit k: rho[a][b] = sum_rest psi[a, rest] * conj(psi[b, rest])
    let r00 = 0
    let r11 = 0
    let r01Re = 0
    let r01Im = 0
    const m = mask(k)
    for (let idx = 0; idx < DIM; idx++) {
      if (idx & m) continue
      const j = idx | m
      const aR = state.re[idx]
      const aI = state.im[idx]
      const bR = state.re[j]
      const bI = state.im[j]
      r00 += aR * aR + aI * aI
      r11 += bR * bR + bI * bI
      r01Re += aR * bR + aI * bI
      r01Im += aI * bR - aR * bI
    }
    purity += r00 * r00 + r11 * r11 + 2 * (r01Re * r01Re + r01Im * r01Im)
  }
  return 2 * (1 - purity / N_QUBITS)
}

/**
 * Finite-shot estimate of <Z_w>: draw `shots` basis states from `p` and average the signs.
 * `rand` returns uniforms in [0, 1) (use `mulberry32` for reproducible noise).
 */
export function sampleExpvals(p: ArrayLike<number>, shots: number, rand: () => number): Float64Array {
  const cdf = new Float64Array(DIM)
  let acc = 0
  for (let i = 0; i < DIM; i++) cdf[i] = acc += p[i]
  const counts = new Float64Array(DIM)
  for (let s = 0; s < shots; s++) {
    const u = rand() * acc
    let i = 0
    while (i < DIM - 1 && cdf[i] <= u) i++
    counts[i] += 1
  }
  for (let i = 0; i < DIM; i++) counts[i] /= shots
  return expvalsFromProbs(counts)
}

export interface QuanvOptions {
  /** If set, estimate each <Z> from this many shots instead of exactly. */
  shots?: number
  rand?: () => number
}

/**
 * Quanvolve a square image (row-major, values in [0, 1], even side) with one or more circuits.
 * Output layout matches Python: channel-major [4F, side/2, side/2], channel 4f + w = <Z_w> of circuit f.
 */
export function quanvolve(image: ArrayLike<number>, specs: CircuitSpec[], opts: QuanvOptions = {}): Float64Array {
  const side = Math.round(Math.sqrt(image.length))
  if (side * side !== image.length || side % 2) throw new Error('image must be square with an even side')
  const g = side / 2
  const out = new Float64Array(N_QUBITS * specs.length * g * g)
  const patch = new Float64Array(N_QUBITS)
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const top = 2 * r * side + 2 * c
      patch[0] = image[top]
      patch[1] = image[top + 1]
      patch[2] = image[top + side]
      patch[3] = image[top + side + 1]
      specs.forEach((spec, f) => {
        const p = probabilities(run(spec, patch))
        const z = opts.shots ? sampleExpvals(p, opts.shots, opts.rand ?? Math.random) : expvalsFromProbs(p)
        for (let w = 0; w < N_QUBITS; w++) out[(N_QUBITS * f + w) * g * g + r * g + c] = z[w]
      })
    }
  }
  return out
}
