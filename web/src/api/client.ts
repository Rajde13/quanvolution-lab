/** Calls to the Python API (`src/quanvlab/api`). Everything here is optional: the site works without it. */
import type { CircuitSpec } from '../quantum/spec'

const DEV_URL = 'http://localhost:7860'
export const API_URL: string = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? DEV_URL : '')

export interface Health {
  status: 'ok'
  pennylane: string
  limits: { max_shots: number; train_size: [number, number]; max_epochs: number; max_depth: number; max_filters: number }
}

export interface SimulateRequest {
  spec: CircuitSpec
  patch: number[]
  shots?: number
  depolarizing?: number
}

export interface SimulateResult {
  probs: number[]
  expvals: number[]
  sampled: { shots: number; counts: number[]; expvals: number[] } | null
  device: string
  pennylane: string
}

/** An error whose message can be shown to the visitor as it is. */
export class ApiError extends Error {}

/** No answer at all: the server is asleep, down or out of reach. */
export class ApiUnreachable extends ApiError {}

async function call<T>(path: string, init: RequestInit, timeoutMs: number): Promise<T> {
  let response: Response
  try {
    response = await fetch(API_URL + path, { ...init, signal: AbortSignal.timeout(timeoutMs) })
  } catch {
    throw new ApiUnreachable('The API did not answer. Check your connection and try again.')
  }
  if (!response.ok) {
    const body: { detail?: unknown } = await response.json().catch(() => ({}))
    throw new ApiError(
      typeof body.detail === 'string' ? body.detail : `The API refused the request (error ${response.status}).`,
    )
  }
  return response.json() as Promise<T>
}

export const getHealth = (timeoutMs = 3000) => call<Health>('/health', {}, timeoutMs)

export const simulate = (body: SimulateRequest) =>
  call<SimulateResult>(
    '/simulate',
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
    20_000,
  )
