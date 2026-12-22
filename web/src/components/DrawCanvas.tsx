import { useEffect, useRef, type PointerEvent } from 'react'
import { paintGray } from '../lib/gray'
import { stroke } from '../model/brush'
import styles from './DrawCanvas.module.css'
import { WindowMarker } from './FeatureMap'

const SIDE = 28

interface Props {
  image: Float32Array
  onChange: (image: Float32Array) => void
  /** Outline this 2x2 patch (0 to 195, row by row). */
  cell?: number
}

/** A 28 x 28 picture you can draw on with a mouse, pen or finger. */
export function DrawCanvas({ image, onChange, cell }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const last = useRef<[number, number] | null>(null)
  const latest = useRef(image) // several moves can arrive before the next render
  useEffect(() => {
    latest.current = image
    if (canvas.current) paintGray(canvas.current, image, SIDE)
  }, [image])

  const draw = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const at: [number, number] = [
      ((e.clientX - box.left) / box.width) * SIDE,
      ((e.clientY - box.top) / box.height) * SIDE,
    ]
    latest.current = stroke(latest.current, SIDE, last.current ?? at, at)
    last.current = at
    onChange(latest.current)
  }

  return (
    <div className={styles.frame}>
      <canvas
        ref={canvas}
        className={styles.canvas}
        role="img"
        aria-label="The image. Draw on it with a mouse or finger, or pick a sample instead."
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId)
          last.current = null
          draw(e)
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) draw(e)
        }}
      />
      {cell !== undefined && <WindowMarker cell={cell} />}
    </div>
  )
}
