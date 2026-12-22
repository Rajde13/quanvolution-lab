import { useEffect, useRef, type KeyboardEvent, type PointerEvent } from 'react'
import { PixelMark } from '../components/PixelGrid'
import { num } from '../lib/format'
import { createScene, type Frame, type Scene, type View } from './scene'
import styles from './SceneCanvas.module.css'

interface Props {
  /** Gives the picture after `elapsed` more milliseconds; it is asked again for as long as it says `moving`. */
  frame?: (elapsed: number) => Frame & { moving: boolean }
  /** Called with true when this browser cannot draw it. */
  onFail: (failed: boolean) => void
  /** The visitor clicked one of the 196 patches of the image. */
  onPick?: (cell: number) => void
  /** Write the height of each arrow beside its qubit. */
  numbers?: boolean
  label: string
  className: string
}

const TURN_KEYS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
}

/** The 3D picture. Drag it, or use the arrow keys, to turn it. */
export function SceneCanvas({ frame, onFail, onPick, numbers, label, className }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const pins = useRef<(HTMLDivElement | null)[]>([])
  const scene = useRef<Scene>(undefined)
  const view = useRef<View>({ turn: 0, tip: 0 })
  const latest = useRef(frame)
  const wake = useRef(() => {})
  /** Where the pointer was last, and how far it has strayed from where it went down. */
  const pressed = useRef<{ x: number; y: number; fromX: number; fromY: number; strayed: number }>(undefined)

  useEffect(() => {
    const el = canvas.current!
    const start = () => {
      try {
        scene.current = createScene(el)
        return true
      } catch (e) {
        console.warn('The 3D picture cannot be drawn here.', e)
        onFail(true)
        return false
      }
    }
    if (!start()) return
    let request = 0
    let last: number | undefined
    let visible = false
    const tick = (now: number) => {
      request = 0
      if (!latest.current || !scene.current) return
      const next = latest.current(last === undefined ? 0 : Math.min(100, now - last))
      scene.current.draw(next, view.current).forEach(({ x, y, radius }, q) => {
        const pin = pins.current[q]
        if (!pin) return
        pin.style.transform = `translate(${x + radius * 0.75}px, ${y - radius * 0.7}px) translateY(-100%)`
        pin.lastElementChild!.textContent = num(next.arrows[q][2])
      })
      last = next.moving ? now : undefined
      if (next.moving) wake.current()
    }
    // no work while it is scrolled out of sight
    wake.current = () => {
      if (visible && !request) request = requestAnimationFrame(tick)
    }
    const sight = new IntersectionObserver((entries) => {
      visible = !!entries.at(-1)?.isIntersecting
      if (visible) return wake.current()
      cancelAnimationFrame(request)
      request = 0
      last = undefined
    })
    const resize = new ResizeObserver(() => wake.current())
    // a graphics reset takes the picture away for a moment; asking to keep the canvas brings it back
    const lost = (e: Event) => {
      e.preventDefault()
      scene.current = undefined
    }
    const restored = () => {
      if (start()) wake.current()
    }
    sight.observe(el)
    resize.observe(el)
    el.addEventListener('webglcontextlost', lost)
    el.addEventListener('webglcontextrestored', restored)
    return () => {
      cancelAnimationFrame(request)
      wake.current = () => {}
      sight.disconnect()
      resize.disconnect()
      el.removeEventListener('webglcontextlost', lost)
      el.removeEventListener('webglcontextrestored', restored)
      const old = scene.current
      scene.current = undefined
      // React's development double-run mounts again on the same canvas, which must keep its context
      setTimeout(() => !el.isConnected && old?.release())
    }
  }, [onFail])

  useEffect(() => {
    latest.current = frame
    wake.current()
  }, [frame])

  const turn = (right: number, down: number) => {
    view.current.turn += right / 200
    view.current.tip = Math.min(0.8, Math.max(-0.5, view.current.tip + down / 300))
    wake.current()
  }
  const at = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    return scene.current?.pick(e.clientX - box.left, e.clientY - box.top)
  }
  const down = (e: PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || !e.isPrimary) return
    e.currentTarget.setPointerCapture(e.pointerId)
    const [x, y] = [e.clientX, e.clientY]
    pressed.current = { x, y, fromX: x, fromY: y, strayed: 0 }
  }
  const move = (e: PointerEvent<HTMLCanvasElement>) => {
    const press = pressed.current
    if (!press) {
      if (onPick) e.currentTarget.dataset.pick = String(at(e) !== undefined)
      return
    }
    if (!e.isPrimary) return
    e.currentTarget.dataset.pick = 'false'
    turn(e.clientX - press.x, e.clientY - press.y)
    press.x = e.clientX
    press.y = e.clientY
    press.strayed = Math.max(press.strayed, Math.hypot(press.x - press.fromX, press.y - press.fromY))
  }
  const up = (e: PointerEvent<HTMLCanvasElement>) => {
    const press = pressed.current
    if (!press || !e.isPrimary) return
    pressed.current = undefined
    if (!onPick || press.strayed > 5) return // that was a turn
    const cell = at(e)
    if (cell !== undefined) onPick(cell)
  }
  const key = (e: KeyboardEvent) => {
    const by = TURN_KEYS[e.key]
    if (!by || e.altKey || e.ctrlKey || e.metaKey) return
    e.preventDefault()
    turn(20 * by[0], 20 * by[1])
  }

  return (
    <div
      className={`${className} ${styles.view}`}
      role="group"
      aria-label="3D view, arrow keys turn it"
      tabIndex={0}
      onKeyDown={key}
    >
      <canvas
        ref={canvas}
        className={styles.canvas}
        role="img"
        aria-label={label}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerCancel={() => (pressed.current = undefined)}
      />
      {numbers && (
        <div className={styles.tags} aria-hidden>
          {[0, 1, 2, 3].map((q) => (
            <div
              key={q}
              className={styles.tag}
              ref={(el) => {
                pins.current[q] = el
              }}
            >
              <PixelMark index={q} />
              <span />
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
