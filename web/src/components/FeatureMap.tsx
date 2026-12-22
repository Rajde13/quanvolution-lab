import { useEffect, useRef } from 'react'
import { paintGray } from '../lib/gray'
import styles from './FeatureMap.module.css'

const GRID = 14

/** Outline of one cell of the 14 x 14 grid: a 2x2 patch on the image, a single pixel on a feature map. */
export function WindowMarker({ cell }: { cell: number }) {
  const percent = 100 / GRID
  return (
    <span
      className={styles.marker}
      style={{
        left: `${(cell % GRID) * percent}%`,
        top: `${Math.floor(cell / GRID) * percent}%`,
        width: `${percent}%`,
        height: `${percent}%`,
      }}
    />
  )
}

interface Props {
  values: ArrayLike<number>
  label: string
  min?: number
  max?: number
  cell?: number
}

/** One 14 x 14 output of a filter, in greyscale. */
export function FeatureMap({ values, label, min = -1, max = 1, cell }: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (ref.current) paintGray(ref.current, values, GRID, min, max)
  }, [values, min, max])
  return (
    <div className={styles.map}>
      <canvas ref={ref} className={styles.canvas} role="img" aria-label={label} />
      {cell !== undefined && <WindowMarker cell={cell} />}
    </div>
  )
}
