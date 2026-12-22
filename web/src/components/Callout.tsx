import type { ReactNode } from 'react'
import styles from './Callout.module.css'

/** The one thing to take away from a page or section. */
export function Callout({ children }: { children: ReactNode }) {
  return (
    <aside className={styles.callout}>
      <p>{children}</p>
    </aside>
  )
}
