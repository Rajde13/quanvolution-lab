// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import samples from '../../../public/samples/samples.json'
import { PlaygroundPage } from './PlaygroundPage'

const fetchMock = vi.fn<() => Promise<Response>>()
beforeEach(() => {
  HTMLCanvasElement.prototype.getContext = () => null
  vi.stubGlobal('fetch', fetchMock)
  fetchMock.mockReset().mockImplementation(async () => new Response(JSON.stringify(samples)))
})
afterEach(cleanup)

const maps = (name: RegExp) => screen.queryAllByRole('img', { name })

test('shows three rows of maps for a sample, and more when filters are added', async () => {
  render(<PlaygroundPage />)
  await screen.findByRole('button', { name: '7' })
  expect(maps(/^Raw pixels/)).toHaveLength(4)
  expect(maps(/^Quantum random/)).toHaveLength(4)
  fireEvent.change(screen.getByLabelText('Filters'), { target: { value: '3' } })
  expect(maps(/^Raw pixels/)).toHaveLength(4)
  expect(maps(/^Classical random/)).toHaveLength(12)
  expect(maps(/^Quantum random/)).toHaveLength(12)
})

test('clearing shows what to do next, and picking a sample brings the maps back', async () => {
  const user = userEvent.setup()
  render(<PlaygroundPage />)
  await screen.findByRole('button', { name: '7' })
  await user.click(screen.getByRole('button', { name: 'Clear' }))
  expect(screen.getByText(/Draw something or pick a sample/)).toBeTruthy()
  expect(maps(/^Quantum random/)).toHaveLength(0)
  await user.click(screen.getByRole('radio', { name: 'Clothes' }))
  await user.click(screen.getByRole('button', { name: 'Bag' }))
  expect(screen.getByRole('button', { name: 'Bag' }).getAttribute('aria-pressed')).toBe('true')
  expect(maps(/^Quantum random/)).toHaveLength(4)
  expect(screen.getByText('Selected: Bag')).toBeTruthy()
})

test('clearing stops the sliding window', async () => {
  const user = userEvent.setup()
  render(<PlaygroundPage />)
  expect(screen.queryByText(/Draw something or pick a sample/)).toBeNull() // not while samples load
  await screen.findByRole('button', { name: '7' })
  await user.click(screen.getByRole('button', { name: 'Slide window' }))
  await user.click(screen.getByRole('button', { name: 'Clear' }))
  expect(screen.getByRole('button', { name: 'Slide window' })).toBeTruthy()
})

test('still invites drawing when the samples do not load', async () => {
  fetchMock.mockResolvedValue(new Response('', { status: 404 }))
  render(<PlaygroundPage />)
  expect(await screen.findByText('The samples did not load. Everything else on this page still works.')).toBeTruthy()
  expect(screen.getByText(/Draw something or pick a sample/)).toBeTruthy()
})
