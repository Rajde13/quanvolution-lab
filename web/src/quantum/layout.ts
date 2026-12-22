import { N_QUBITS, type Op } from './spec'

/** Column of every op, packed to the left; a CNOT also takes up the wires it crosses. */
export function layoutOps(ops: Op[]): { columns: number[]; count: number } {
  const next = Array<number>(N_QUBITS).fill(0)
  const columns = ops.map((op) => {
    const lo = Math.min(...op.wires)
    const hi = Math.max(...op.wires)
    const col = Math.max(...next.slice(lo, hi + 1))
    next.fill(col + 1, lo, hi + 1)
    return col
  })
  return { columns, count: Math.max(...next) }
}
