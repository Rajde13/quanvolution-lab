/**
 * Circuit specs: the same JSON format as `CircuitSpec` in `src/quanvlab/circuits.py`.
 * Wire 0 is the most significant bit of a basis-state index; patch pixels map to wires as
 * [top-left, top-right, bottom-left, bottom-right] -> [0, 1, 2, 3]; each pixel x is encoded as RY(pi * x).
 */
import { mulberry32 } from './rng'

export const N_QUBITS = 4
export const DIM = 16

export const ROTATIONS = ['RX', 'RY', 'RZ'] as const
export const ENTANGLERS = ['none', 'ring', 'all'] as const

export type Rotation = (typeof ROTATIONS)[number]
export type Gate = Rotation | 'CNOT'
export type Entangler = (typeof ENTANGLERS)[number]

export interface Op {
  gate: Gate
  wires: number[]
  param?: number
}

export interface CircuitSpec {
  version: 1
  name: string
  n_qubits: 4
  encoding: 'ry_pi'
  depth: number
  entangler: Entangler
  seed: number | null
  ops: Op[]
}

export function entanglingPairs(entangler: Entangler): [number, number][] {
  if (entangler === 'none') return []
  if (entangler === 'ring') return [0, 1, 2, 3].map((i) => [i, (i + 1) % N_QUBITS])
  const pairs: [number, number][] = []
  for (let i = 0; i < N_QUBITS; i++) for (let j = i + 1; j < N_QUBITS; j++) pairs.push([i, j])
  return pairs
}

/** Same algorithm and draw order as `random_spec` in Python: gate draw, then angle draw, per rotation. */
export function randomSpec(
  seed: number,
  depth = 1,
  entangler: Entangler = 'ring',
  name = '',
): CircuitSpec {
  if (!Number.isInteger(depth) || depth < 1) throw new Error('depth must be an integer >= 1')
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new Error('seed must fit in 32 bits')
  const rng = mulberry32(seed)
  const ops: Op[] = []
  for (let layer = 0; layer < depth; layer++) {
    for (let w = 0; w < N_QUBITS; w++) {
      const gate = ROTATIONS[Math.floor(rng() * ROTATIONS.length)]
      ops.push({ gate, wires: [w], param: rng() * 2.0 * Math.PI })
    }
    for (const [a, b] of entanglingPairs(entangler)) ops.push({ gate: 'CNOT', wires: [a, b] })
  }
  return {
    version: 1,
    name: name || `random-s${seed}-d${depth}-${entangler}`,
    n_qubits: 4,
    encoding: 'ry_pi',
    depth,
    entangler,
    seed,
    ops,
  }
}

/** The circuits an experiment uses, one per filter: same seed rule as `circuit_specs` in Python. */
export const circuitSpecs = (seed: number, nFilters: number, depth: number, entangler: Entangler) =>
  Array.from({ length: nFilters }, (_, f) => randomSpec(seed * 1000 + f, depth, entangler))

/** Validate untrusted JSON (e.g. a fetched spec) with the same rules as Python's `validate`. */
export function parseSpec(data: unknown): CircuitSpec {
  const d = data as Partial<CircuitSpec>
  if (!d || typeof d !== 'object') throw new Error('spec must be an object')
  if (d.version !== 1) throw new Error(`unsupported spec version ${String(d.version)}`)
  if (d.n_qubits !== N_QUBITS) throw new Error('only 4-qubit circuits are supported')
  if (d.encoding !== 'ry_pi') throw new Error(`unsupported encoding ${String(d.encoding)}`)
  if (!ENTANGLERS.includes(d.entangler as Entangler)) throw new Error('unknown entangler')
  if (!Array.isArray(d.ops)) throw new Error('ops must be an array')
  for (const op of d.ops) {
    const inRange = Array.isArray(op.wires) && op.wires.every((w) => Number.isInteger(w) && w >= 0 && w < N_QUBITS)
    if (!inRange) throw new Error('wire out of range')
    if ((ROTATIONS as readonly string[]).includes(op.gate)) {
      if (op.wires.length !== 1 || typeof op.param !== 'number' || !Number.isFinite(op.param))
        throw new Error('rotation needs one wire and a finite param')
    } else if (op.gate === 'CNOT') {
      if (op.wires.length !== 2 || op.wires[0] === op.wires[1] || op.param !== undefined)
        throw new Error('CNOT needs two distinct wires and no param')
    } else {
      throw new Error(`unknown gate ${String(op.gate)}`)
    }
  }
  return d as CircuitSpec
}
