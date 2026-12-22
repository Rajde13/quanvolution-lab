// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { SceneCanvas } from './SceneCanvas'
import type { Frame, View } from './scene'

const gl = vi.hoisted(() => ({ made: 0, works: true, views: [] as { turn: number; tip: number }[] }))
vi.mock('./scene', () => ({
  createScene: () => {
    if (!gl.works) throw new Error('no WebGL 2')
    gl.made++
    return {
      draw: (_: Frame, view: View) => {
        gl.views.push({ ...view })
        return [0, 1, 2, 3].map(() => ({ x: 0, y: 0, radius: 1 }))
      },
      pick: () => 48,
      release: () => {},
    }
  },
}))

const onPick = vi.fn()
const onFail = vi.fn()
const frame = () => ({ arrows: [0.1, 0.2, 0.3, -0.4].map((z) => [0, 0, z]), moving: false }) as unknown as Frame & { moving: boolean }

beforeEach(() => {
  Object.assign(gl, { made: 0, works: true, views: [] })
  onPick.mockReset()
  onFail.mockReset()
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  vi.stubGlobal('requestAnimationFrame', (draw: (now: number) => void) => (draw(0), 0))
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      seen: (entries: { isIntersecting: boolean }[]) => void
      constructor(seen: (entries: { isIntersecting: boolean }[]) => void) {
        this.seen = seen
      }
      observe() {
        this.seen([{ isIntersecting: true }])
      }
      disconnect() {}
    },
  )
  HTMLElement.prototype.setPointerCapture = () => {}
})
afterEach(cleanup)

const open = () => {
  render(<SceneCanvas frame={frame} onFail={onFail} onPick={onPick} numbers label="picture" className="" />)
  return screen.getByRole('img', { name: 'picture' })
}
const at = (x: number, y = 0, more = {}) => ({ clientX: x, clientY: y, button: 0, isPrimary: true, pointerId: 1, ...more })

test('a click picks a patch; a drag, a right click and a second finger do not', () => {
  const canvas = open()
  const press = (from: object, to: object[], end: object) => {
    fireEvent.pointerDown(canvas, from)
    to.forEach((p) => fireEvent.pointerMove(canvas, p))
    fireEvent.pointerUp(canvas, end)
  }
  press(at(10), [at(80), at(10)], at(10)) // out and back again is still a drag
  press(at(10, 0, { button: 2 }), [], at(10, 0, { button: 2 }))
  press(at(10, 0, { isPrimary: false }), [], at(10, 0, { isPrimary: false }))
  expect(onPick).not.toHaveBeenCalled()
  press(at(10), [at(12)], at(12))
  expect(onPick).toHaveBeenCalledExactlyOnceWith(48)
})

test('the front follows a drag, and the arrow keys turn it the same way', () => {
  const canvas = open()
  fireEvent.pointerDown(canvas, at(0))
  fireEvent.pointerMove(canvas, at(100))
  fireEvent.pointerUp(canvas, at(100))
  const dragged = gl.views.at(-1)!.turn
  expect(dragged).toBeGreaterThan(0)
  fireEvent.keyDown(screen.getByRole('group'), { key: 'ArrowRight' })
  expect(gl.views.at(-1)!.turn).toBeGreaterThan(dragged)
  const { tip } = gl.views.at(-1)!
  fireEvent.keyDown(screen.getByRole('group'), { key: 'ArrowDown' })
  expect(gl.views.at(-1)!.tip).toBeGreaterThan(tip)
})

test('the numbers are the heights of the arrows being drawn', () => {
  open()
  for (const z of ['0.10', '0.20', '0.30', '−0.40']) expect(screen.getByText(z)).toBeTruthy()
})

test('comes back after a graphics reset, and gives up only when it cannot start', () => {
  const canvas = open()
  const lost = new Event('webglcontextlost', { cancelable: true })
  canvas.dispatchEvent(lost)
  expect(lost.defaultPrevented).toBe(true) // otherwise the browser never restores it
  const drawn = gl.views.length
  canvas.dispatchEvent(new Event('webglcontextrestored'))
  expect(gl.made).toBe(2)
  expect(gl.views.length).toBeGreaterThan(drawn)
  expect(onFail).not.toHaveBeenCalled()
  gl.works = false
  canvas.dispatchEvent(new Event('webglcontextrestored'))
  expect(onFail).toHaveBeenCalledWith(true)
})
