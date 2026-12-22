// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, expect, test, vi } from 'vitest'
import { ApiStatus } from './ApiStatus'

afterEach(cleanup)

test('keeps keyboard focus from pressing "Try again" until the API is back', async () => {
  const onRetry = vi.fn()
  const { rerender } = render(<ApiStatus state="offline" onRetry={onRetry} />)
  await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
  expect(onRetry).toHaveBeenCalledOnce()
  rerender(<ApiStatus state="waking" onRetry={onRetry} />)
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Try again' }))
  rerender(<ApiStatus state="online" onRetry={onRetry} />)
  expect(screen.queryByRole('button')).toBeNull()
  expect(document.activeElement).toBe(screen.getByRole('status'))
})

test('offers no retry when the site has no API address', () => {
  render(<ApiStatus state="offline" />)
  expect(screen.queryByRole('button')).toBeNull()
})
