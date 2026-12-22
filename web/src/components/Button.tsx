import type { ButtonHTMLAttributes } from 'react'
import { Link, type LinkProps } from 'react-router'
import styles from './Button.module.css'

type Variant = { variant?: 'primary' | 'secondary' }

/** `disabled` keeps the button focusable, so keyboard users do not lose their place when it switches off. */
export function Button({
  variant = 'secondary',
  disabled = false,
  onClick,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & Variant) {
  return (
    <button
      type="button"
      className={`${styles.button} ${styles[variant]}`}
      aria-disabled={disabled}
      onClick={disabled ? undefined : onClick}
      {...props}
    />
  )
}

/** A link to another page that looks like a button. */
export function ButtonLink({ variant = 'secondary', ...props }: LinkProps & Variant) {
  return <Link className={`${styles.button} ${styles[variant]}`} {...props} />
}
