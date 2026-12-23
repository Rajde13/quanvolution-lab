import type { ReactNode } from 'react'
import styles from './SplitSection.module.css'

/** A section under a line across the page: its heading, with any text beside the content, then the content. */
export function SplitSection({ title, text, children }: { title: string; text?: ReactNode; children: ReactNode }) {
  return (
    <section className={styles.section}>
      <div className={styles.text}>
        <h2>{title}</h2>
        {text}
      </div>
      <div className={styles.content}>{children}</div>
    </section>
  )
}
