// @vitest-environment jsdom
/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { ClassifyPage } from './ClassifyPage'
import { summary } from './summary'

const fetchMock = vi.fn<(url: string) => Promise<Response>>()
const fromDisk = async (url: string) => new Response(new Uint8Array(readFileSync(`public/${url.replace(import.meta.env.BASE_URL, '')}`)))
beforeEach(() => {
  HTMLCanvasElement.prototype.getContext = () => null
  HTMLCanvasElement.prototype.setPointerCapture = () => {}
  HTMLCanvasElement.prototype.hasPointerCapture = () => true
  vi.stubGlobal('fetch', fetchMock)
  fetchMock.mockReset().mockImplementation(fromDisk)
})
afterEach(cleanup)

const models = () => within(screen.getByRole('figure')).getAllByRole('heading', { level: 3 })
const pad = () => {
  const canvas = screen.getByRole('img', { name: /^The image. Draw on it/ })
  canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 28, height: 28 }) as DOMRect
  return canvas
}

test('five models read a sample, and say who is right', async () => {
  render(<ClassifyPage />)
  expect(screen.getByText('Loading the models…')).toBeTruthy()
  expect(await screen.findByText('The right answer is 5. All five get it.')).toBeTruthy()
  expect(models().map((h) => h.textContent)).toEqual([
    'Raw pixels',
    'Classical random filter',
    'Classical learned filter',
    'Quantum random filter',
    'Quantum learned filter',
  ])
  expect(screen.getByText('98.7% right on average')).toBeTruthy() // results/e1.json: raw, cnn, mnist
})

test('never shows the answer to one picture beside the guesses for another', async () => {
  const user = userEvent.setup()
  render(<ClassifyPage />)
  await screen.findByText(/^The right answer is 5/)
  const said = new Set<string>()
  const watch = new MutationObserver(() => said.add(document.querySelector('[aria-live]')?.textContent ?? ''))
  watch.observe(document.body, { childList: true, characterData: true, subtree: true })
  await user.click(screen.getByRole('button', { name: '7' }))
  await user.click(screen.getByRole('button', { name: '3' })) // a hard one: two models take it for an 8
  expect(await screen.findByText('The right answer is 3. Three of the five get it.')).toBeTruthy()
  expect(screen.getAllByText('Wrong')).toHaveLength(2)
  watch.disconnect()
  expect([...said]).toEqual(['The right answer is 7. All five get it.', 'The right answer is 3. Three of the five get it.'])
})

test('reads a drawing, wherever it is on the pad, and clears it', async () => {
  const user = userEvent.setup()
  render(<ClassifyPage />)
  await screen.findByText(/^The right answer is 5/)
  await user.click(screen.getByRole('button', { name: 'Clear' }))
  expect(screen.getByText('Draw a digit or pick a sample to see their guesses.')).toBeTruthy()
  // a small 1 in the left corner
  fireEvent.pointerDown(pad(), { clientX: 5, clientY: 4, pointerId: 1 })
  fireEvent.pointerMove(pad(), { clientX: 5, clientY: 16, pointerId: 1 })
  expect(await screen.findByText('All five say 1.')).toBeTruthy()
  expect(screen.getByRole('img', { name: 'Your drawing as the models see it' })).toBeTruthy()
  expect(screen.queryByText('Wrong')).toBeNull() // nobody knows what was meant
})

test('clothes get their own models and no pad; the drawing is still there afterwards', async () => {
  const user = userEvent.setup()
  render(<ClassifyPage />)
  await screen.findByText(/^The right answer is 5/)
  fireEvent.pointerDown(pad(), { clientX: 14, clientY: 14, pointerId: 1 })
  await user.click(screen.getByRole('radio', { name: 'Clothes' }))
  expect(await screen.findByText(/^The right answer is Ankle boot/)).toBeTruthy()
  expect(screen.queryByRole('img', { name: /Draw on it/ })).toBeNull()
  await user.click(screen.getByRole('button', { name: 'Trousers' }))
  expect(screen.getByText(/^The right answer is Trousers/)).toBeTruthy()
  await user.click(screen.getByRole('radio', { name: 'Digits' }))
  expect(screen.getByRole('img', { name: 'Your drawing as the models see it' })).toBeTruthy()
  expect(fetchMock.mock.calls.filter(([url]) => url.endsWith('mnist-raw.onnx'))).toHaveLength(1) // not loaded twice
})

test('fewer measurements change the quantum models only', async () => {
  render(<ClassifyPage />)
  await screen.findByText(/^The right answer is 5/)
  const shares = () => within(screen.getByRole('figure')).getAllByRole('table').map((t) => t.innerHTML)
  const exact = shares()
  fireEvent.change(screen.getByLabelText('Measurements'), { target: { value: '0' } })
  const rough = shares()
  expect(rough.slice(0, 3)).toEqual(exact.slice(0, 3))
  expect(rough[3]).not.toBe(exact[3])
  expect(rough[4]).not.toBe(exact[4])
})

test('says so when the models do not load', async () => {
  fetchMock.mockImplementation(async (url) => (url.includes('models/') ? new Response('', { status: 404 }) : fromDisk(url)))
  render(<ClassifyPage />)
  expect((await screen.findByRole('alert')).textContent).toBe('The models did not load. Reload the page to try again.')
})

test('sums up the guesses in plain words', () => {
  expect(summary(['3', '3', '3', '3', '3'])).toBe('All five say 3.')
  expect(summary(['8', '3', '3', '3', '3'])).toBe('They disagree: four say 3, one says 8.')
  expect(summary(['8', '3', '3', '3', '3'], '3')).toBe('The right answer is 3. Four of the five get it.')
  expect(summary(['8', '8', '8', '8', '3'], '3')).toBe('The right answer is 3. One of the five gets it.')
  expect(summary(['8', '8', '8', '8', '8'], '3')).toBe('The right answer is 3. None of the five gets it.')
})
