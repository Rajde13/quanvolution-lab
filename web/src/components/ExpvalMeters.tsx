import { PIXEL_NAMES, num } from '../lib/format'
import { grayCss } from '../lib/gray'
import styles from './ExpvalMeters.module.css'
import { PixelMark } from './PixelGrid'

/** The four readouts: each qubit's average result on a -1 to +1 scale, and the grey it becomes. */
export function ExpvalMeters({ expvals }: { expvals: ArrayLike<number> }) {
  return (
    <ul className={styles.list}>
      {PIXEL_NAMES.map((name, w) => {
        const z = expvals[w]
        return (
          <li key={name}>
            <PixelMark index={w} label={`Qubit ${w + 1}, ${name} pixel`} />
            <span className={styles.scale} aria-hidden>
              <span className={styles.needle} style={{ left: `${50 * (z + 1)}%` }} />
            </span>
            <span className={styles.value}>{num(z)}</span>
            <span className={styles.pixel} style={{ background: grayCss(z, -1, 1) }} aria-hidden />
          </li>
        )
      })}
    </ul>
  )
}
