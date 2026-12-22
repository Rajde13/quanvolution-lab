import { useEffect, useRef } from 'react'
import { PIXEL_NAMES, num } from '../lib/format'
import { grayCss, paintGray, textOnGray } from '../lib/gray'
import styles from './PixelGrid.module.css'

/** A tiny 2x2 patch with one pixel filled: says which pixel (and so which qubit) something belongs to. */
export function PixelMark({ index, size = 16, label }: { index: number; size?: number; label?: string }) {
  return (
    <svg
      className={styles.mark}
      width={size}
      height={size}
      viewBox="0 0 16 16"
      {...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': true })}
    >
      <path className={styles.markGrid} d="M.5.5h15v15H.5zM8 .5v15M.5 8h15" />
      <rect className={styles.markPixel} x={index % 2 ? 8 : 0} y={index > 1 ? 8 : 0} width="8" height="8" />
    </svg>
  )
}

/** The 2x2 patch as four sliders: drag across a pixel, or focus it and use the arrow keys. */
export function PatchEditor({ values, onChange }: { values: number[]; onChange: (values: number[]) => void }) {
  return (
    <div className={styles.patch} role="group" aria-label="Patch of four pixels">
      {PIXEL_NAMES.map((name, i) => (
        <label
          key={name}
          className={styles.cell}
          style={{ background: grayCss(values[i]), color: textOnGray(values[i]) }}
        >
          <span aria-hidden>{num(values[i])}</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={values[i]}
            aria-label={`Brightness of the ${name} pixel`}
            onChange={(e) => onChange(values.map((v, j) => (j === i ? Number(e.target.value) : v)))}
          />
        </label>
      ))}
    </div>
  )
}

/** A square greyscale picture. */
export function PixelGrid({ values, side, label }: { values: ArrayLike<number>; side: number; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (ref.current) paintGray(ref.current, values, side)
  }, [values, side])
  return <canvas ref={ref} className={styles.picture} role="img" aria-label={label} />
}
