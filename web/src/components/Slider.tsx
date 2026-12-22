import { useId } from 'react'
import styles from './Field.module.css'

interface Props {
  label: string
  value: number
  min: number
  max: number
  step?: number
  onChange: (value: number) => void
  /** The value in words, shown beside the label and read out by screen readers. */
  valueText?: string
}

export function Slider({ label, value, min, max, step = 1, onChange, valueText = String(value) }: Props) {
  const id = useId()
  return (
    <div className={styles.field}>
      <div className={styles.head}>
        <label htmlFor={id}>{label}</label>
        {/* aria-valuetext already reads this out; a live region would repeat it, endlessly when a slider plays */}
        <output htmlFor={id} aria-live="off">{valueText}</output>
      </div>
      <input
        id={id}
        className={styles.range}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={valueText}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  )
}
