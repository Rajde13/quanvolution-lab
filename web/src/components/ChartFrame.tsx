import type { ReactNode } from 'react'
import styles from './ChartFrame.module.css'

/** A chart or picture with its caption and, when it shows several series, their legend. */
export function ChartFrame({ caption, legend, children }: { caption: ReactNode; legend?: ReactNode; children: ReactNode }) {
  return (
    <figure className={styles.frame}>
      {legend}
      {children}
      <figcaption>{caption}</figcaption>
    </figure>
  )
}
