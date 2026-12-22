import { useCallback, useRef } from 'react'
import type { CircuitSpec } from '../../quantum/spec'
import { SceneCanvas } from '../../scene/SceneCanvas'
import styles from './WalkView.module.css'
import { walkFrame, type Shown } from './walk'

interface Props {
  spec: CircuitSpec
  target: Shown
  cell: number
  step: number
  onPick: (cell: number) => void
  onFail: (failed: boolean) => void
}

/** Moves every value a share `k` of the way to its target; says whether it is still under way. */
function approach(shown: Float64Array, target: ArrayLike<number>, k: number): boolean {
  let moving = false
  for (let i = 0; i < shown.length; i++) {
    const gap = target[i] - shown[i]
    if (k < 1 && Math.abs(gap) > 0.002) {
      shown[i] += gap * k
      moving = true
    } else shown[i] = target[i]
  }
  return moving
}

/** The 3D view, gliding from whatever it shows now to the step, patch and image it is given. */
export function WalkView({ spec, target, cell, step, onPick, onFail }: Props) {
  const glide = useRef<{ from: number; to: number; share: number }>(undefined)
  const pos = useRef<number>(undefined)
  const shown = useRef<{ image: Float64Array; outputs: Float64Array; patch: Float64Array }>(undefined)

  const frame = useCallback(
    (elapsed: number) => {
      const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
      pos.current ??= still ? step : -1
      shown.current ??= {
        image: Float64Array.from(target.image),
        outputs: Float64Array.from(target.outputs),
        patch: Float64Array.from(target.patch),
      }
      if (glide.current?.to !== step) {
        glide.current = { from: Math.min(pos.current, spec.ops.length + 1), to: step, share: 0 } // it can get shorter
      }
      const { from } = glide.current!
      const steps = Math.abs(step - from)
      glide.current!.share += elapsed / (1100 * Math.min(2, Math.max(1, steps)))
      const share = still ? 1 : Math.min(1, glide.current!.share)
      pos.current = share === 1 ? step : from + (step - from) * share

      const now = shown.current
      const k = still ? 1 : 1 - Math.exp(-elapsed / 110)
      const settling = [
        approach(now.image, target.image, k),
        approach(now.outputs, target.outputs, k),
        approach(now.patch, target.patch, k),
      ].some(Boolean)
      return { ...walkFrame(spec, now, cell, pos.current, steps > 3 && share < 1), moving: settling || pos.current !== step }
    },
    [spec, target, cell, step],
  )

  return (
    <SceneCanvas
      frame={frame}
      onPick={onPick}
      onFail={onFail}
      numbers
      className={styles.view}
      label="An image built from blocks. Four of its pixels light up four spheres, one per qubit, each with an arrow for its state. Below, how strongly the four outputs react. The heights of the arrows are listed under What comes out."
    />
  )
}
