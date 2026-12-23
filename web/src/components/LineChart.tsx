import { useState, type PointerEvent } from 'react'
import { num } from '../lib/format'
import { percent, ticks } from '../lib/ticks'
import type { Estimate } from '../model/results'
import styles from './LineChart.module.css'

type Point = Pick<Estimate, 'mean'> & Partial<Estimate>
export interface Series {
  name: string
  /** Which of the fixed colours; the noise levels are darker steps of the quantum one. */
  tone: 'raw' | 'classical' | 'quantum' | 'quantum2' | 'quantum3'
  /** Hollow marks on a dashed line, for the random one of two filters of a kind. */
  hollow?: boolean
  points: Point[]
}

interface Props {
  /** Places along the bottom, 0 to 1; without a label there is a value but no mark on the axis. */
  x: { at: number; name: string; label?: string }[]
  xTitle: string
  yTitle: string
  series: Series[]
  unit: 'percent' | 'points' | 'number'
  /** What the zero line stands for in a chart of differences. */
  zero?: string
}

/** Lines over a shared axis. Pointing at the chart reads out every line at that place; the table has all of it. */
export function LineChart({ x, xTitle, yTitle, series, unit, zero }: Props) {
  const [active, setActive] = useState<number>()
  const axis = ticks([...series.flatMap((s) => s.points.map((p) => p.mean)), ...(zero ? [0] : [])])
  const digits = axis.every(Number.isInteger) ? 0 : 1
  const write = (v: number, d = unit === 'number' ? 2 : 1) =>
    (unit === 'points' && v > 0 && Number(v.toFixed(d)) ? '+' : '') + num(v, d) + (unit === 'percent' ? '%' : '')
  const marks = x.length <= 8 // on a long line they would run into each other

  const find = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const at = (e.clientX - box.left) / box.width
    setActive(x.reduce((best, p, i) => (Math.abs(p.at - at) < Math.abs(x[best].at - at) ? i : best), 0))
  }

  return (
    <div className={styles.chart}>
      <ul className={styles.legend}>
        {series.map((s) => (
          <li key={s.name} className={styles[s.tone]}>
            <Key hollow={s.hollow} />
            {s.name}
          </li>
        ))}
      </ul>
      <div className={styles.frame} aria-hidden="true">
        <p className={styles.title}>{yTitle}</p>
        <div className={styles.yAxis}>
          {axis.map((t) => (
            <span key={t} style={{ bottom: `${percent(t, axis)}%` }}>
              {write(t, digits)}
            </span>
          ))}
        </div>
        <div className={styles.plot} onPointerMove={find} onPointerDown={find} onPointerLeave={() => setActive(undefined)}>
          {axis.map((t) => (
            <i key={t} className={zero && t === 0 ? styles.zero : styles.grid} style={{ bottom: `${percent(t, axis)}%` }} />
          ))}
          {zero && (
            <span className={styles.zeroName} style={{ bottom: `${percent(0, axis)}%` }}>
              {zero}
            </span>
          )}
          {active !== undefined && <i className={styles.cross} style={{ left: `${100 * x[active].at}%` }} />}
          <svg viewBox="0 0 100 100" preserveAspectRatio="none">
            {series.map((s) => (
              <polyline
                key={s.name}
                className={`${styles[s.tone]} ${s.hollow ? styles.dashed : ''}`}
                points={s.points.map((p, i) => `${100 * x[i].at},${100 - percent(p.mean, axis)}`).join(' ')}
              />
            ))}
          </svg>
          {series.map((s) =>
            s.points.map(
              (p, i) =>
                (marks || i === active) && (
                  <i
                    key={`${s.name} ${i}`}
                    className={`${styles.mark} ${styles[s.tone]} ${s.hollow ? styles.hollow : ''}`}
                    style={{ left: `${100 * x[i].at}%`, bottom: `${percent(p.mean, axis)}%` }}
                  />
                ),
            ),
          )}
          {active !== undefined && (
            <div className={styles.readout} data-side={x[active].at > 0.5 ? 'left' : 'right'} style={{ left: `${100 * x[active].at}%` }}>
              <p>{x[active].name}</p>
              {series.map((s) => (
                <p key={s.name} className={styles[s.tone]}>
                  <Key hollow={s.hollow} />
                  {write(s.points[active].mean)} <span>{s.name}</span>
                </p>
              ))}
            </div>
          )}
        </div>
        <div className={styles.xAxis}>
          {x.map((p) => p.label && (
            <span key={p.name} style={{ left: `${100 * p.at}%` }}>
              {p.label}
            </span>
          ))}
        </div>
        <p className={styles.xTitle}>{xTitle}</p>
      </div>
      <details>
        <summary>Show the numbers</summary>
        <div className={styles.scroller} role="region" aria-label={`${yTitle}, all numbers`} tabIndex={0}>
          <table>
            <thead>
              <tr>
                <th scope="col">{xTitle}</th>
                {series.map((s) => (
                  <th key={s.name} scope="col">
                    {s.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {x.map((p, i) => (
                <tr key={p.name}>
                  <th scope="row">{p.name}</th>
                  {series.map(({ name, points }) => (
                    <td key={name}>
                      {write(points[i].mean)}
                      {points[i].lo !== undefined && (
                        <small>
                          {write(points[i].lo)} to {write(points[i].hi!)}
                        </small>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}

const Key = ({ hollow }: { hollow?: boolean }) => (
  <svg className={styles.key} viewBox="0 0 28 12" aria-hidden="true">
    <path className={hollow ? styles.dashed : undefined} d="M0 6h28" />
    <rect className={hollow ? styles.hollowKey : undefined} x="10" y="2" width="8" height="8" />
  </svg>
)
