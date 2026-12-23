// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import samples from '../public/samples/samples.json'
import App from './App'
import { PATHS } from './paths'

let still = false
const webgl = vi.hoisted(() => ({ works: false }))
vi.mock('./scene/scene', () => ({
  createScene: () => {
    if (!webgl.works) throw new Error('no WebGL 2')
    return { draw: () => [], pick: () => undefined, release: () => {} }
  },
}))
beforeEach(() => {
  still = false
  webgl.works = false
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  HTMLCanvasElement.prototype.getContext = () => null
  class Observer {
    observe() {}
    disconnect() {}
  }
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('matchMedia', () => ({ matches: still }))
  vi.stubGlobal('fetch', async () => new Response(JSON.stringify(samples)))
})
afterEach(cleanup)

const open = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  )

test.each([
  ['/', 'Quanvolution Lab', 'Home'],
  ['/circuit', 'Inside one filter', 'Inside one filter'],
  ['/playground', 'Playground', 'Playground'],
  ['/classify', 'Classify', 'Classify'],
  ['/results', 'Results', 'Results'],
  ['/about', 'About', 'About'],
  ['/no-such-page', 'Quanvolution Lab', 'Home'],
])('%s shows its page and marks it in the menu', async (path, heading, link) => {
  open(path)
  expect((await screen.findByRole('heading', { level: 1 })).textContent).toBe(heading)
  expect(screen.getByRole('link', { current: 'page' }).textContent).toBe(link)
})

test('every page in the menu gets its own HTML file in the build', () => {
  open('/about')
  const menu = within(screen.getByRole('navigation', { name: 'Pages' })).getAllByRole('link')
  expect(menu.map((a) => a.getAttribute('href'))).toEqual(['/', ...PATHS])
})

test('following a link starts at the top of the new page', async () => {
  const scrollTo = vi.fn()
  vi.stubGlobal('scrollTo', scrollTo)
  open('/')
  expect(scrollTo).not.toHaveBeenCalled()
  fireEvent.click(within(screen.getByRole('main')).getByRole('link', { name: 'Inside one filter' }))
  expect((await screen.findByRole('heading', { level: 1 })).textContent).toBe('Inside one filter')
  expect(scrollTo).toHaveBeenCalledWith(0, 0)
  expect(document.activeElement).toBe(screen.getByRole('main'))
})

test('without WebGL the intro keeps its words and drops the picture and its controls', async () => {
  open('/')
  expect(await screen.findByRole('img', { name: /^Ankle boot, quantum/ })).toBeTruthy() // the samples have loaded
  expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('Quanvolution Lab')
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Pause' })).toBeNull())
  expect(screen.queryByText(/a test image/)).toBeNull()
})

test('the intro can be paused, and starts still for visitors who asked for less motion', async () => {
  webgl.works = true
  // an unanswered fetch: the picture is still on its way
  vi.stubGlobal('fetch', () => new Promise(() => {}))
  const { unmount } = open('/')
  fireEvent.click(screen.getByRole('button', { name: 'Pause' }))
  expect(screen.getByRole('button', { name: 'Play' })).toBeTruthy()
  unmount()
  still = true
  open('/')
  expect(screen.getByRole('button', { name: 'Play' })).toBeTruthy()
})
