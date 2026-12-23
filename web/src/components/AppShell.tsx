import { useEffect, useRef, type ReactNode } from 'react'
import { Link, NavLink, NavigationType, useLocation, useNavigationType } from 'react-router'
import styles from './AppShell.module.css'
import { PixelMark } from './PixelGrid'

export const REPO_URL = 'https://github.com/Rajde13/quanvolution-lab'

export function AppShell({ pages, children }: { pages: { path: string; label: string }[]; children: ReactNode }) {
  const main = useRef<HTMLElement>(null)
  const { pathname } = useLocation()
  const byLink = useNavigationType() === NavigationType.Push
  useEffect(() => {
    if (!byLink) return // the browser handles first loads and Back itself
    window.scrollTo(0, 0)
    main.current?.focus({ preventScroll: true })
  }, [pathname, byLink])

  const home = pathname === '/' // its black intro runs up behind the header
  return (
    <div className={`${styles.shell} ${home ? styles.home : ''}`}>
      <a className={styles.skip} href="#main">
        Skip to content
      </a>
      <header className={styles.header} data-theme={home ? 'night' : undefined}>
        {!home && (
          <Link className={styles.brand} to="/">
            <PixelMark index={3} size={20} />
            Quanvolution Lab
          </Link>
        )}
        <nav aria-label="Pages">
          <ul className={styles.nav}>
            {pages.map((p) => (
              <li key={p.path}>
                <NavLink to={p.path} end>
                  {p.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </header>
      <main ref={main} id="main" className={styles.main} tabIndex={-1}>
        {children}
      </main>
      <footer className={styles.footer}>
        <p>
          See the <a href={REPO_URL}>code on GitHub</a>.
        </p>
      </footer>
    </div>
  )
}
