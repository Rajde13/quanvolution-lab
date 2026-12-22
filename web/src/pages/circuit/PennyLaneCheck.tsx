import { useState } from 'react'
import { ApiError, ApiUnreachable, simulate, type SimulateResult } from '../../api/client'
import { useApiStatus } from '../../api/useApiStatus'
import { ApiStatus } from '../../components/ApiStatus'
import { Button } from '../../components/Button'
import { PixelMark } from '../../components/PixelGrid'
import { Slider } from '../../components/Slider'
import { PIXEL_NAMES, num } from '../../lib/format'
import { expvals } from '../../quantum/sim'
import type { CircuitSpec } from '../../quantum/spec'
import styles from './PennyLaneCheck.module.css'

const SHOTS = [16, 64, 256, 1024, 4096, 16_384, 65_536]

/** Runs the same circuit in PennyLane on the server and puts its numbers beside the browser's. */
export function PennyLaneCheck({ spec, patch }: { spec: CircuitSpec; patch: number[] }) {
  const { state, retry } = useApiStatus()
  const [shotsIndex, setShotsIndex] = useState(3)
  const [noise, setNoise] = useState(0)
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<{ key: string; result?: SimulateResult; error?: string }>()

  const shots = SHOTS[shotsIndex]
  const key = JSON.stringify([spec, patch, shots, noise]) // a result only counts for what was sent
  const current = answer?.key === key ? answer : undefined
  const result = current?.result
  const browser = expvals(spec, patch)

  const check = async () => {
    setBusy(true)
    try {
      setAnswer({ key, result: await simulate({ spec, patch, shots, depolarizing: noise }) })
    } catch (e) {
      if (e instanceof ApiUnreachable) retry?.() // the status line below says what is going on
      setAnswer({ key, error: e instanceof ApiError ? e.message : 'Something went wrong. Try again.' })
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className={styles.check}>
      <h2>Check it with PennyLane</h2>
      <p>
        The numbers above come from a small simulator in your browser. Run the same circuit in PennyLane, a widely used
        quantum library, and compare. Real devices also repeat each measurement a limited number of times and make
        errors, so you can add both.
      </p>
      <div className={styles.controls}>
        <Slider
          label="Measurements"
          value={shotsIndex}
          min={0}
          max={SHOTS.length - 1}
          onChange={setShotsIndex}
          valueText={shots.toLocaleString('en')}
        />
        <Slider
          label="Error per gate"
          value={noise}
          min={0}
          max={0.1}
          step={0.005}
          onChange={setNoise}
          valueText={`${num(100 * noise, 1)}%`}
        />
        <Button variant="primary" onClick={check} disabled={state !== 'online' || busy}>
          {busy ? 'Checking…' : 'Check with PennyLane'}
        </Button>
      </div>
      <ApiStatus state={state} onRetry={retry} />
      {current?.error && (
        <p role="alert" className={styles.error}>
          {current.error}
        </p>
      )}
      {answer && !current && !busy && <p role="status">The circuit or its settings changed. Check again to compare.</p>}
      {result && (
        <div className={styles.result} role="region" aria-label="Comparison with PennyLane" tabIndex={0}>
          <table>
            <caption>
              {noise > 0
                ? 'Average result per qubit. The browser column has no gate errors, so a gap is expected.'
                : 'Average result per qubit.'}
            </caption>
            <thead>
              <tr>
                <th scope="col">Output pixel</th>
                <th scope="col">Browser</th>
                <th scope="col">PennyLane, exact</th>
                <th scope="col">PennyLane, {result.sampled?.shots.toLocaleString('en')} measurements</th>
              </tr>
            </thead>
            <tbody>
              {PIXEL_NAMES.map((name, w) => (
                <tr key={name}>
                  <th scope="row">
                    <PixelMark index={w} /> {name}
                  </th>
                  <td>{num(browser[w], 4)}</td>
                  <td>{num(result.expvals[w], 4)}</td>
                  <td>{num(result.sampled?.expvals[w] ?? NaN, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
