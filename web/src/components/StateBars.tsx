import { num } from '../lib/format'
import styles from './StateBars.module.css'

/** Probability of each of the 16 basis states. A table, so the numbers are there for everyone. */
export function StateBars({ probs }: { probs: ArrayLike<number> }) {
  return (
    <table className={styles.table}>
      <thead className={styles.hidden}>
        <tr>
          <th scope="col">Qubits 1 to 4</th>
          <th scope="col">Bar</th>
          <th scope="col">Probability</th>
        </tr>
      </thead>
      <tbody>
        {Array.from(probs, (p, i) => (
          <tr key={i}>
            <th scope="row">{i.toString(2).padStart(4, '0')}</th>
            <td className={styles.track}>
              <div className={styles.bar} style={{ width: `${100 * p}%` }} />
            </td>
            <td className={styles.value}>{num(100 * p, 0)}%</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
