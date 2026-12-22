import { useCallback, useEffect, useState } from 'react'
import { API_URL, getHealth } from './client'

/** checking: first request; waking: no answer yet, a sleeping server can take a minute; offline: gave up. */
export type ApiState = 'checking' | 'waking' | 'online' | 'offline'

const RETRY_MS = 5000
const GIVE_UP_MS = 75_000

/** `retry` checks again; it is missing when the site was built without an API address. */
export function useApiStatus(): { state: ApiState; retry?: () => void } {
  const [state, setState] = useState<ApiState>(API_URL ? 'checking' : 'offline')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!API_URL) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout>
    const started = Date.now()
    const check = async () => {
      try {
        await getHealth()
        if (!stopped) setState('online')
      } catch {
        if (stopped) return
        if (Date.now() - started > GIVE_UP_MS) return setState('offline')
        setState('waking')
        timer = setTimeout(check, RETRY_MS)
      }
    }
    void check()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [attempt])

  const retry = useCallback(() => {
    setState('checking')
    setAttempt((n) => n + 1)
  }, [])
  return { state, retry: API_URL ? retry : undefined }
}
