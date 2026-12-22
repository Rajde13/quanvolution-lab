import { useEffect, useRef, useState } from 'react'
import type { ApiState } from '../api/useApiStatus'
import styles from './ApiStatus.module.css'
import { Button } from './Button'

const MESSAGES: Record<ApiState, string> = {
  checking: 'Connecting to the Python API…',
  waking: 'The Python API is waking up. This can take a minute.',
  online: 'The Python API is ready.',
  offline: 'The Python API is offline. Everything else on this page still works.',
}

export function ApiStatus({ state, onRetry }: { state: ApiState; onRetry?: () => void }) {
  const [retried, setRetried] = useState(false) // keep the pressed button in place, so focus is not lost
  const retry = () => {
    setRetried(true)
    onRetry?.()
  }
  const message = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    // the button goes away once the API answers; if it had focus, hand that to the good news
    if (retried && state === 'online' && document.activeElement === document.body)
      message.current?.focus({ preventScroll: true })
  }, [retried, state])
  return (
    <div className={styles.status}>
      <p ref={message} role="status" tabIndex={-1}>{MESSAGES[state]}</p>
      {onRetry && (state === 'offline' || (retried && state !== 'online')) && (
        <Button onClick={retry} disabled={state !== 'offline'}>
          Try again
        </Button>
      )}
    </div>
  )
}
