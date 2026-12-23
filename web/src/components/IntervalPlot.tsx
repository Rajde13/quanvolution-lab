import type { ReactNode } from 'react'
import { num } from '../lib/format'
import { percent, ticks } from '../lib/ticks'
import type { Estimate } from '../model/results'
import styles from './IntervalPlot.module.css'

interface Row extends Estimate {
  id: string
  label: ReactNode
  /** Left out for a difference, which belongs to no single series. */
  kind?: 'raw' | 'classical' | 'quantum'
}

interface Props {
  rows: Row[]
  unit: 'percent' | 'points'
}

/** Averages as dots on a shared axis, each on a line that spans its 95% interval, with the numbers beside them. */
export function IntervalPlot({ rows, unit }: Props) {
  const points = unit === 'points'
  const axis = ticks([...rows.flatMap((r) => [r.lo, r.hi]), ...(points ? [0] : [])])
  const write = (v: number, digits = 1) => (points && v > 0 && Number(v.toFixed(digits)) ? '+' : '') + num(v, digits)
  const end = points ? '' : '%'
  const digits = axis.every(Number.isInteger) ? 0 : 1
  return (
    <div className={styles.plot}>
      <ul>
        {rows.map((r) => (
          <li key={r.id}>
            <span className={styles.label}>{r.label}</span>
            <span className={styles.track} aria-hidden="true">
              {axis.map((t) => (
                <i key={t} className={points && t === 0 ? styles.zero : styles.grid} style={{ left: `${percent(t, axis)}%` }} />
              ))}
              <span className={styles[r.kind ?? 'difference']}>
                <i
                  className={styles.interval}
                  style={{ left: `${percent(r.lo, axis)}%`, right: `${100 - percent(r.hi, axis)}%` }}
                />
                <i className={styles.mean} style={{ left: `${percent(r.mean, axis)}%` }} />
              </span>
            </span>
            <span className={styles.value}>
              {write(r.mean)}
              {end}{' '}
              <small>
                {write(r.lo)} to {write(r.hi)}
              </small>
            </span>
          </li>
        ))}
      </ul>
      <div className={styles.axis} aria-hidden="true">
        {axis.map((t) => (
          <span key={t} style={{ left: `${percent(t, axis)}%` }}>
            {write(t, digits)}
            {end}
          </span>
        ))}
      </div>
    </div>
  )
}
