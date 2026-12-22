import { useMemo } from 'react'
import { Link } from 'react-router'
import { ChartFrame } from '../../components/ChartFrame'
import { CircuitDiagram } from '../../components/CircuitDiagram'
import { FeatureMap } from '../../components/FeatureMap'
import { SeriesName } from '../../components/SeriesName'
import { cosFeatures, randomCosParams, rawFeatures } from '../../model/classical'
import { useSamples } from '../../model/samples'
import { quanvolve } from '../../quantum/sim'
import { circuitSpecs } from '../../quantum/spec'
import styles from './HomePage.module.css'
import { Intro } from './Intro'

const SPECS = circuitSpecs(7, 1, 1, 'ring')
const PATCH = [0.9, 0.35, 0.1, 0.7]

export function HomePage() {
  const { samples, failed } = useSamples()
  const image = samples?.fashion[9].image
  const maps = useMemo(() => {
    if (!image) return
    const third = (values: Float64Array) => values.subarray(2 * 14 * 14, 3 * 14 * 14) // of the four outputs
    return [
      { kind: 'raw' as const, name: 'Raw pixels', min: 0, values: third(rawFeatures(image)) },
      { kind: 'classical' as const, name: 'Classical random filter', min: -1, values: third(cosFeatures(image, randomCosParams(7, 1))) },
      { kind: 'quantum' as const, name: 'Quantum random filter', min: -1, values: third(quanvolve(image, SPECS)) },
    ]
  }, [image])

  return (
    <>
      <Intro samples={samples} failed={failed} />
      <section className={styles.entry}>
        <div className={styles.text}>
          <h2>
            <Link to="/circuit">Inside one filter</Link>
          </h2>
          <p>
            The filter looks at four neighbouring pixels at a time. Each one turns a qubit, random gates mix the four, and
            every qubit is measured to give one new pixel. Step through it gate by gate.
          </p>
        </div>
        <ChartFrame caption="The circuit behind the picture above, stopped at its first link between two qubits.">
          <CircuitDiagram spec={SPECS[0]} patch={PATCH} step={5} />
        </ChartFrame>
      </section>
      <section className={styles.wide}>
        <div className={styles.text}>
          <h2>
            <Link to="/playground">Playground</Link>
          </h2>
          <p>
            Draw something, or pick a digit or a piece of clothing, and compare a quantum filter with a random classical
            one that has nothing quantum about it.
          </p>
        </div>
        {maps ? (
          <ChartFrame caption="An ankle boot after no filter, a random classical filter and a random quantum filter.">
            <div className={styles.maps}>
              {maps.map((m) => (
                <div key={m.kind}>
                  <FeatureMap values={m.values} min={m.min} label={`Ankle boot, ${m.name.toLowerCase()}`} />
                  <SeriesName kind={m.kind}>{m.name}</SeriesName>
                </div>
              ))}
            </div>
          </ChartFrame>
        ) : failed ? (
          <p role="alert" className={styles.error}>
            The example images did not load. The pages themselves still work.
          </p>
        ) : (
          <p role="status">Loading the examples…</p>
        )}
      </section>
    </>
  )
}
