import type { ReactNode } from 'react'
import styles from './SeriesName.module.css'

/** A filter's name behind the coloured square that stands for its kind in every chart. */
export function SeriesName({ kind, children }: { kind: 'raw' | 'classical' | 'quantum'; children: ReactNode }) {
  return <span className={`${styles.name} ${styles[kind]}`}>{children}</span>
}
