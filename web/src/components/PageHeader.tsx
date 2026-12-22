import type { ReactNode } from 'react'
import styles from './PageHeader.module.css'

export function PageHeader({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header className={styles.header}>
      <title>{`${title} | Quanvolution Lab`}</title>
      <h1>{title}</h1>
      <p className={styles.lead}>{children}</p>
    </header>
  )
}
