import { useMemo } from 'react'
import { Link } from 'react-router'
import { ChartFrame } from '../../components/ChartFrame'
import { CircuitDiagram } from '../../components/CircuitDiagram'
import { FeatureMap } from '../../components/FeatureMap'
import { IntervalPlot } from '../../components/IntervalPlot'
import { SeriesName } from '../../components/SeriesName'
import { FILTERS } from '../../lib/format'
import { cosFeatures, randomCosParams, rawFeatures } from '../../model/classical'
import { FRONTENDS, accuracy } from '../../model/results'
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
      { ...FILTERS.raw, min: 0, values: third(rawFeatures(image)) },
      { ...FILTERS.c_random, min: -1, values: third(cosFeatures(image, randomCosParams(7, 1))) },
      { ...FILTERS.q_random, min: -1, values: third(quanvolve(image, SPECS)) },
    ]
  }, [image])

  return (
    <>
      <Intro samples={samples} failed={failed} />
      <section className={styles.entry}>
        <div className={styles.text}>
          <h2>
            <Link to="/results">The quantum filters did not win</Link>
          </h2>
          <p>
            The same small network was trained five times behind each filter. It did best on the raw pixels, with no
            filter at all, for clothes and for digits. The random quantum filter did no better than a random classical
            one.
          </p>
          <p>
            The results show how large the gaps are and how sure they are. You can also{' '}
            <Link to="/classify">put a drawing of your own to the five models</Link>.
          </p>
        </div>
        <ChartFrame caption="Pictures of clothes named correctly, out of 10,000 the network had never seen. Averages over five runs, with 95% intervals.">
          <IntervalPlot
            unit="percent"
            rows={FRONTENDS.map((f) => ({
              id: f,
              label: <SeriesName kind={FILTERS[f].kind}>{FILTERS[f].name}</SeriesName>,
              kind: FILTERS[f].kind,
              ...accuracy('fashion', 'cnn', f),
            }))}
          />
        </ChartFrame>
      </section>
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
