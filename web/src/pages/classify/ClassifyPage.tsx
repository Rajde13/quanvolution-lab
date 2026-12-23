import { useDeferredValue, useMemo, useState } from 'react'
import { Button } from '../../components/Button'
import { ChartFrame } from '../../components/ChartFrame'
import { DrawCanvas } from '../../components/DrawCanvas'
import { PageHeader } from '../../components/PageHeader'
import { PixelGrid } from '../../components/PixelGrid'
import { SamplePicker } from '../../components/SamplePicker'
import { SeriesName } from '../../components/SeriesName'
import { Slider } from '../../components/Slider'
import { FILTERS, SHOTS, num, shotsText } from '../../lib/format'
import { averageAccuracy } from '../../model/averages'
import { centreDigit } from '../../model/preprocess'
import { useSamples, type Dataset, type Sample } from '../../model/samples'
import { useClassifiers } from '../../model/useClassifiers'
import { mulberry32 } from '../../quantum/rng'
import styles from './ClassifyPage.module.css'
import { summary } from './summary'

const BLANK = new Float32Array(28 * 28)
const FIRST: Record<Dataset, number> = { mnist: 5, fashion: 9 } // samples to start with

export function ClassifyPage() {
  const { samples, failed } = useSamples()
  const [dataset, setDataset] = useState<Dataset>('mnist')
  const [picked, setPicked] = useState<Partial<Record<Dataset, Sample>>>({})
  const [drawn, setDrawn] = useState<Float32Array>() // set once the visitor draws or clears
  const [shotsIndex, setShotsIndex] = useState(SHOTS.length - 1)

  const drawing = dataset === 'mnist' ? drawn : undefined
  const sample = drawing ? undefined : (picked[dataset] ?? samples?.[dataset][FIRST[dataset]])
  const image = drawing ?? sample?.image ?? BLANK
  const empty = image.every((v) => v === 0)
  const seen = useMemo(() => (drawing ? centreDigit(drawing) : image), [drawing, image])

  // The pen stays ahead of the models; everything about their answers comes from `asked`, so it changes together.
  const now = useMemo(() => ({ dataset, image: seen, label: sample?.label }), [dataset, seen, sample])
  const asked = useDeferredValue(now)
  const blank = asked.image.every((v) => v === 0)
  const { classifiers, failed: modelsFailed } = useClassifiers(asked.dataset)
  const shots = SHOTS[shotsIndex]
  const answers = useMemo(
    () =>
      classifiers?.map(({ frontend, classify }) => {
        const chances = classify(asked.image, { shots, rand: mulberry32(1) })
        const order = chances.map((_, i) => i).sort((a, b) => chances[b] - chances[a])
        return { frontend, chances, top: order.slice(0, 3) }
      }),
    [classifiers, asked, shots],
  )
  const names = samples?.[asked.dataset].map((s) => s.label) ?? Array.from({ length: 10 }, (_, i) => String(i))

  const message = !answers
    ? 'Loading the models…'
    : !blank
      ? summary(
          answers.map((a) => names[a.top[0]]),
          asked.label,
        )
      : asked.dataset === 'mnist' && (samples || failed || drawing)
        ? 'Draw a digit or pick a sample to see their guesses.'
        : ''

  return (
    <>
      <PageHeader title="Classify">
        Draw a digit or pick a picture, and see what five small models make of it. They have the same design and
        differ only in the filter in front.
      </PageHeader>

      <div className={styles.bench}>
        <section className={styles.input}>
          <h2>The image</h2>
          {dataset === 'mnist' ? (
            <>
              <DrawCanvas image={image} onChange={setDrawn} />
              <div>
                <Button onClick={() => setDrawn(BLANK)} disabled={empty}>
                  Clear
                </Button>
              </div>
              {drawing && !empty && (
                <div className={styles.seen}>
                  <PixelGrid values={seen} side={28} label="Your drawing as the models see it" />
                  <p>What the models see: your drawing, centred and sized like the digits they learned from.</p>
                </div>
              )}
            </>
          ) : (
            sample && (
              <div className={styles.view}>
                <PixelGrid values={image} side={28} label={sample.label} />
              </div>
            )
          )}
          <SamplePicker
            samples={samples}
            failed={failed}
            dataset={dataset}
            onDataset={setDataset}
            picked={sample}
            onPick={(s) => {
              setPicked({ ...picked, [dataset]: s })
              if (dataset === 'mnist') setDrawn(undefined)
            }}
          />
        </section>

        <section className={styles.outputs}>
          <h2>What the models say</h2>
          {modelsFailed ? (
            <p role="alert" className={styles.error}>
              The models did not load. Reload the page to try again.
            </p>
          ) : (
            <p aria-live="polite">{message}</p>
          )}
          {answers && !blank && (
            <>
              <ChartFrame caption="The three likeliest answers of each model. Every model here comes from a single training run, so one picture says little about which filter is better. For that, look at the percentages under the names: averages over five runs, each tested on 10,000 pictures.">
                <ul className={styles.models}>
                  {answers.map(({ frontend, chances, top }) => {
                    const { name, kind } = FILTERS[frontend]
                    const wrong = asked.label !== undefined && names[top[0]] !== asked.label
                    return (
                      <li key={frontend}>
                        <div>
                          <h3>
                            <SeriesName kind={kind}>{name}</SeriesName>
                          </h3>
                          <p className={styles.muted}>{num(100 * averageAccuracy(asked.dataset, frontend), 1)}% right on average</p>
                        </div>
                        <p className={styles.guess}>
                          {names[top[0]]}
                          {(wrong || chances[top[0]] < 0.5) && <small>{wrong ? 'Wrong' : 'Unsure'}</small>}
                        </p>
                        <table className={styles.bars}>
                          <tbody>
                            {top.map((k) => (
                              <tr key={k}>
                                <th scope="row">{names[k]}</th>
                                <td className={styles.track}>
                                  <div className={styles[kind]} style={{ width: `${100 * chances[k]}%` }} />
                                </td>
                                <td>{num(100 * chances[k], 0)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </li>
                    )
                  })}
                </ul>
              </ChartFrame>
              <div className={styles.noise}>
                <Slider
                  label="Measurements"
                  value={shotsIndex}
                  min={0}
                  max={SHOTS.length - 1}
                  onChange={setShotsIndex}
                  valueText={shotsText(shots)}
                />
                <p className={styles.muted}>
                  Only the quantum filters need them. A real quantum computer has to measure each circuit many times and
                  take the average. With few measurements that average is rough, and a guess can change for
                  better or worse by luck.
                </p>
              </div>
            </>
          )}
        </section>
      </div>
    </>
  )
}
