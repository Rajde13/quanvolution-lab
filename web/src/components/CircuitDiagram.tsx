import { useEffect, useRef } from 'react'
import { PIXEL_NAMES, num, piAngle } from '../lib/format'
import { layoutOps } from '../quantum/layout'
import { N_QUBITS, type CircuitSpec } from '../quantum/spec'
import styles from './CircuitDiagram.module.css'
import { PixelMark } from './PixelGrid'

const COL = 56
const ROW = 56
const LEFT = 32
const BOX_W = 48
const BOX_H = 40

/** Centre of a column; column 0 is the encoding. */
const x = (col: number) => LEFT + COL * col + COL / 2
const y = (wire: number) => ROW * wire + ROW / 2

interface Props {
  spec: CircuitSpec
  patch: number[]
  /** 0 = encoding, 1..n = that many gates applied, n + 1 = measurement. */
  step: number
}

export function CircuitDiagram({ spec, patch, step }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  const { columns, count } = layoutOps(spec.ops)
  const last = count + 1
  const width = LEFT + COL * (last + 1)
  const activeColumn = step === 0 ? 0 : step > spec.ops.length ? last : columns[step - 1] + 1
  const look = (at: number) => (at === step ? styles.active : at < step ? styles.done : styles.todo)

  useEffect(() => {
    const el = scroller.current
    if (el) el.scrollLeft = x(activeColumn) - el.clientWidth / 2
  }, [activeColumn, count])

  return (
    <div ref={scroller} className={styles.scroller} role="region" aria-label="Circuit diagram" tabIndex={0}>
      <svg
        width={width}
        height={ROW * N_QUBITS}
        role="img"
        aria-label={`Four qubits. Each is set from one pixel, then ${spec.ops.length} gates act on them, then all four are measured.`}
      >
        {PIXEL_NAMES.map((name, w) => (
          <g key={name}>
            <line className={styles.wire} x1={16} x2={width} y1={y(w)} y2={y(w)} />
            <g transform={`translate(0 ${y(w) - 8})`}>
              <PixelMark index={w} />
            </g>
            <Box x={x(0)} y={y(w)} className={look(0)} title="RY" detail={`${num(patch[w])}π`} />
            <g className={look(spec.ops.length + 1)} transform={`translate(${x(last)} ${y(w)})`}>
              <rect x={-BOX_W / 2} y={-BOX_H / 2} width={BOX_W} height={BOX_H} />
              <path className={styles.meter} d="M-14 8a14 14 0 0 1 28 0M0 8l9-14" />
            </g>
          </g>
        ))}
        {spec.ops.map((op, i) => {
          const cx = x(columns[i] + 1)
          if (op.gate !== 'CNOT')
            return (
              <Box key={i} x={cx} y={y(op.wires[0])} className={look(i + 1)} title={op.gate} detail={piAngle(op.param!)} />
            )
          const [control, target] = op.wires
          return (
            <g key={i} className={look(i + 1)}>
              <line className={styles.link} x1={cx} x2={cx} y1={y(control)} y2={y(target)} />
              <circle className={styles.control} cx={cx} cy={y(control)} r={5} />
              <circle className={styles.target} cx={cx} cy={y(target)} r={12} />
              <path className={styles.link} d={`M${cx - 12} ${y(target)}h24M${cx} ${y(target) - 12}v24`} />
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function Box(p: { x: number; y: number; className: string; title: string; detail: string }) {
  return (
    <g className={p.className} transform={`translate(${p.x} ${p.y})`}>
      <rect x={-BOX_W / 2} y={-BOX_H / 2} width={BOX_W} height={BOX_H} />
      <text y={-3}>{p.title}</text>
      <text y={13}>{p.detail}</text>
    </g>
  )
}
