// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import samples from '../../../public/samples/samples.json'
import { num } from '../../lib/format'
import { decodePixels } from '../../model/samples'
import { expvals } from '../../quantum/sim'
import { circuitSpecs } from '../../quantum/spec'
import { CircuitPage } from './CircuitPage'

const PATCH = [0.9, 0.35, 0.1, 0.7]
/** Samples that never arrive: the page then walks through its own four pixels. */
const WAITING = new Promise<Response>(() => {})
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status })
const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>()
const simulated = (z: number[]) => ({
  probs: [],
  expvals: z,
  sampled: { shots: 1024, counts: [], expvals: z },
  device: 'default.qubit',
  pennylane: '0.45.1',
})

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock)
  HTMLCanvasElement.prototype.getContext = () => null
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  fetchMock.mockReset().mockImplementation(async (url) =>
    url.endsWith('samples.json') ? WAITING : url.endsWith('/health') ? json({ status: 'ok' }) : json(simulated([0.1, 0.2, 0.3, 0.4])),
  )
})
afterEach(cleanup)

test('steps from encoding through every gate to the measurement', async () => {
  const user = userEvent.setup()
  render(<CircuitPage />)
  expect(screen.getByRole('heading', { name: 'Load the pixels' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Back' }).getAttribute('aria-disabled')).toBe('true')
  const next = screen.getByRole('button', { name: 'Next step' })
  await user.click(next)
  expect(screen.getByRole('heading', { name: /^Gate 1 of 8/ })).toBeTruthy()
  for (let i = 0; i < 8; i++) await user.click(next)
  expect(screen.getByRole('heading', { name: 'Measure all four qubits' })).toBeTruthy()
  expect(next.getAttribute('aria-disabled')).toBe('true')
  expect(document.activeElement).toBe(next) // still focused, so keyboard users keep their place
  // the four readouts are the simulator's output for the whole circuit
  for (const z of expvals(circuitSpecs(7, 1, 1, 'ring')[0], PATCH)) expect(screen.getAllByText(num(z)).length).toBeGreaterThan(0)
})

test('a shorter circuit never leaves the page on a gate that no longer exists', async () => {
  const user = userEvent.setup()
  render(<CircuitPage />)
  fireEvent.change(screen.getByLabelText('Depth'), { target: { value: '4' } })
  await user.click(screen.getByRole('radio', { name: '3. Measure' }))
  fireEvent.change(screen.getByLabelText('Depth'), { target: { value: '1' } })
  expect(screen.getByRole('heading', { name: 'Measure all four qubits' })).toBeTruthy()
})

test('once measured it stays measured when the circuit grows, and Back still goes one gate back', async () => {
  const user = userEvent.setup()
  render(<CircuitPage />)
  for (let i = 0; i < 9; i++) await user.click(screen.getByRole('button', { name: 'Next step' }))
  fireEvent.change(screen.getByLabelText('Depth'), { target: { value: '2' } })
  expect(screen.getByRole('heading', { name: 'Measure all four qubits' })).toBeTruthy()
  await user.click(screen.getByRole('button', { name: 'Back' }))
  expect(screen.getByRole('heading', { name: /^Gate 16 of 16/ })).toBeTruthy()
})

test('compares with PennyLane, and drops the result once the inputs change', async () => {
  const user = userEvent.setup()
  render(<CircuitPage />)
  await screen.findByText('The Python API is ready.')
  await user.click(screen.getByRole('button', { name: 'Check with PennyLane' }))
  const table = await screen.findByRole('table', { name: /Average result/ })
  expect(within(table).getAllByText('0.4000')).toHaveLength(2)
  const sent = JSON.parse(String(fetchMock.mock.lastCall?.[1]?.body))
  sent.patch.forEach((v: number, i: number) => expect(v).toBeCloseTo(PATCH[i], 6))
  expect(sent).toMatchObject({ shots: 1024, depolarizing: 0, spec: { seed: 7000 } })
  fireEvent.change(screen.getByLabelText('Brightness of the top-left pixel'), { target: { value: '0.2' } })
  expect(screen.queryByRole('table', { name: /Average result/ })).toBeNull()
  expect(screen.getByText(/Check again to compare/)).toBeTruthy()
})

test('says why the check is unavailable while the API is not answering', async () => {
  fetchMock.mockRejectedValue(new TypeError('offline'))
  render(<CircuitPage />)
  await screen.findByText(/waking up/)
  expect(screen.getByRole('button', { name: 'Check with PennyLane' }).getAttribute('aria-disabled')).toBe('true')
})

test('shows the reason when the API refuses', async () => {
  const user = userEvent.setup()
  fetchMock.mockImplementation(async (url) =>
    url.endsWith('samples.json') ? WAITING : url.endsWith('/health') ? json({ status: 'ok' }) : json({ detail: 'Too many requests. Try again in 9 s.' }, 429),
  )
  render(<CircuitPage />)
  await screen.findByText('The Python API is ready.')
  await user.click(screen.getByRole('button', { name: 'Check with PennyLane' }))
  expect((await screen.findByRole('alert')).textContent).toBe('Too many requests. Try again in 9 s.')
})

test('re-checks the API when a request gets no answer', async () => {
  const user = userEvent.setup()
  render(<CircuitPage />)
  await screen.findByText('The Python API is ready.')
  fetchMock.mockRejectedValue(new TypeError('connection lost'))
  await user.click(screen.getByRole('button', { name: 'Check with PennyLane' }))
  await screen.findByText(/waking up/)
  expect(screen.getByRole('alert').textContent).toMatch(/did not answer/)
  expect(screen.queryByText('The Python API is ready.')).toBeNull()
})

test('reads the picked spot of the picked image, and keeps a changed pixel when the window moves away', async () => {
  const user = userEvent.setup()
  fetchMock.mockImplementation(async (url) => json(url.endsWith('samples.json') ? samples : { status: 'ok' }))
  render(<CircuitPage />)
  await user.click(await screen.findByRole('button', { name: '8' }))
  const window = screen.getByLabelText('Window position')
  fireEvent.change(window, { target: { value: '48' } }) // row 4, column 7
  const image = decodePixels(samples.mnist[8].pixels)
  const pixel = () => screen.getByLabelText<HTMLInputElement>('Brightness of the bottom-right pixel')
  expect(pixel().valueAsNumber).toBeCloseTo(image[7 * 28 + 13], 2)
  fireEvent.change(pixel(), { target: { value: '0.25' } })
  expect(screen.queryByText('Selected: 8')).toBeNull()
  fireEvent.change(window, { target: { value: '0' } })
  expect(pixel().valueAsNumber).toBe(0)
  fireEvent.change(window, { target: { value: '48' } })
  expect(pixel().valueAsNumber).toBe(0.25)
})

/** The pad is 28 pixels wide on screen here, so a pointer at (x, y) is over that pixel. */
const pad = () => {
  const canvas = screen.getByRole('img', { name: /^The image. Draw on it/ })
  canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 28, height: 28 }) as DOMRect
  canvas.setPointerCapture = () => {}
  canvas.hasPointerCapture = () => true
  return canvas
}
const brightness = () =>
  ['top-left', 'top-right', 'bottom-left', 'bottom-right'].map(
    (name) => screen.getByLabelText<HTMLInputElement>(`Brightness of the ${name} pixel`).valueAsNumber,
  )

test('reads an image of your own: the window finds the drawing, then stays where it is', async () => {
  const user = userEvent.setup()
  fetchMock.mockImplementation(async (url) => json(url.endsWith('samples.json') ? samples : { status: 'ok' }))
  render(<CircuitPage />)
  await screen.findByRole('button', { name: '8' })
  await user.click(screen.getByRole('button', { name: 'Clear' }))
  expect(screen.queryByText(/^Selected/)).toBeNull()
  expect(screen.getByText('Draw something or pick a sample.')).toBeTruthy()
  expect(brightness()).toEqual([0, 0, 0, 0])

  fireEvent.pointerDown(pad(), { clientX: 20, clientY: 20, pointerId: 1 })
  expect(Math.max(...brightness())).toBeGreaterThan(0)
  const window = screen.getByLabelText<HTMLInputElement>('Window position')
  const found = window.value
  fireEvent.pointerMove(pad(), { clientX: 8, clientY: 8, pointerId: 1 })
  expect(window.value).toBe(found)

  await user.click(screen.getByRole('button', { name: '8' }))
  expect(screen.getByText('Selected: 8')).toBeTruthy()
})

test('without WebGL it says so, and every step is still there in words and numbers', async () => {
  render(<CircuitPage />)
  expect(await screen.findByText(/cannot draw the 3D view/)).toBeTruthy()
  expect(screen.queryByRole('img', { name: /built from blocks/ })).toBeNull()
  expect(screen.getByRole('img', { name: /^Four qubits/ })).toBeTruthy()
})
