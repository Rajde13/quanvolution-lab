import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Button } from '../../components/Button'
import { ChartFrame } from '../../components/ChartFrame'
import { DrawCanvas } from '../../components/DrawCanvas'
import { FeatureMap } from '../../components/FeatureMap'
import { PageHeader } from '../../components/PageHeader'
import { SamplePicker } from '../../components/SamplePicker'
import { Select } from '../../components/Select'
import { SeriesName } from '../../components/SeriesName'
import { Slider } from '../../components/Slider'
import { ENTANGLER_OPTIONS, PIXEL_NAMES, layers, place } from '../../lib/format'
import { cosFeatures, randomCosParams, rawFeatures } from '../../model/classical'
import { useSamples, type Dataset, type Sample } from '../../model/samples'
import { mulberry32 } from '../../quantum/rng'
import { quanvolve } from '../../quantum/sim'
import { circuitSpecs, type Entangler } from '../../quantum/spec'
import styles from './PlaygroundPage.module.css'

const CELLS = 14 * 14
const SHOTS = [16, 64, 256, 1024, undefined] // undefined: exact averages
const BLANK = new Float32Array(28 * 28)

export function PlaygroundPage() {
  const { samples, failed } = useSamples()
  const [dataset, setDataset] = useState<Dataset>('mnist')
  const [drawing, setDrawing] = useState<Float32Array>() // set once the visitor draws or clears
  const [picked, setPicked] = useState<Sample>()
  const [seed, setSeed] = useState(7)
  const [depth, setDepth] = useState(1)
  const [filters, setFilters] = useState(1)
  const [entangler, setEntangler] = useState<Entangler>('ring')
  const [shotsIndex, setShotsIndex] = useState(SHOTS.length - 1)
  const [cell, setCell] = useState(90)
  const [playing, setPlaying] = useState(false)

  const sample = drawing ? undefined : (picked ?? samples?.mnist[3])
  const image = drawing ?? sample?.image ?? BLANK
  const empty = image.every((v) => v === 0)
  const loading = !drawing && !samples && !failed

  // Filtering takes a few milliseconds, so let the sliders and the pen stay ahead of it.
  const input = useDeferredValue(image)
  const raw = useMemo(() => rawFeatures(input), [input])
  const classical = useMemo(() => cosFeatures(input, randomCosParams(seed, filters)), [input, seed, filters])
  const quantum = useMemo(() => {
    return quanvolve(input, circuitSpecs(seed, filters, depth, entangler), { shots: SHOTS[shotsIndex], rand: mulberry32(seed) })
  }, [input, seed, filters, depth, entangler, shotsIndex])

  useEffect(() => {
    if (!playing) return
    const timer = setInterval(() => setCell((c) => (c + 1) % CELLS), 80)
    return () => clearInterval(timer)
  }, [playing])

  const shots = SHOTS[shotsIndex]
  const mapsPerFilter = (i: number) => (filters > 1 ? `filter ${Math.floor(i / 4) + 1}, ` : '')
  const rows = [
    {
      title: 'Raw pixels',
      kind: 'raw' as const,
      caption: 'No filter: the same pixels, sorted into four smaller pictures.',
      values: raw,
      min: 0,
      label: (i: number) => `Raw pixels, ${PIXEL_NAMES[i]} of each patch`,
    },
    {
      title: 'Classical random filter',
      kind: 'classical' as const,
      caption: 'Random weights and a cosine. This is the fair rival: random too, but nothing quantum about it.',
      values: classical,
      min: -1,
      label: (i: number) => `Classical random filter, ${mapsPerFilter(i)}output ${(i % 4) + 1}`,
    },
    {
      title: 'Quantum random filter',
      kind: 'quantum' as const,
      caption: shots
        ? `A random four-qubit circuit, each output averaged over ${shots.toLocaleString('en')} measurements.`
        : 'A random four-qubit circuit, one output per qubit.',
      values: quantum,
      min: -1,
      label: (i: number) => `Quantum random filter, ${mapsPerFilter(i)}${PIXEL_NAMES[i % 4]} qubit`,
    },
  ]

  return (
    <>
      <PageHeader title="Playground">
        Slide the same image through three filters and compare what each one passes on. Everything updates as you draw.
      </PageHeader>

      <div className={styles.settings} role="group" aria-label="Filter settings">
        <Slider label="Seed" value={seed} min={0} max={99} onChange={setSeed} />
        <Slider
          label="Filters"
          value={filters}
          min={1}
          max={4}
          onChange={setFilters}
          valueText={`${filters} (${4 * filters} outputs)`}
        />
        <Slider
          label="Depth"
          value={depth}
          min={1}
          max={4}
          onChange={setDepth}
          valueText={layers(depth)}
        />
        <Select label="Links between qubits" value={entangler} options={ENTANGLER_OPTIONS} onChange={setEntangler} />
        <Slider
          label="Measurements"
          value={shotsIndex}
          min={0}
          max={SHOTS.length - 1}
          onChange={setShotsIndex}
          valueText={shots ? shots.toLocaleString('en') : 'Exact'}
        />
      </div>

      <div className={styles.bench}>
        <section className={styles.input}>
          <h2>The image</h2>
          <DrawCanvas image={image} onChange={setDrawing} cell={empty ? undefined : cell} />
          <div className={styles.actions}>
            <Button onClick={() => {
              setPlaying(false)
              setDrawing(BLANK)
            }} disabled={empty}>
              Clear
            </Button>
            <Button onClick={() => setPlaying(!playing)} disabled={empty}>
              {playing ? 'Pause window' : 'Slide window'}
            </Button>
          </div>
          <Slider
            label="Window position"
            value={cell}
            min={0}
            max={CELLS - 1}
            onChange={(c) => {
              setPlaying(false)
              setCell(c)
            }}
            valueText={place(cell)}
          />
          <SamplePicker
            samples={samples}
            failed={failed}
            dataset={dataset}
            onDataset={setDataset}
            picked={sample}
            onPick={(s) => {
              setPicked(s)
              setDrawing(undefined)
            }}
          />
        </section>

        <div className={styles.outputs}>
          {empty ? (
            !loading && (
              <p className={styles.empty}>Draw something or pick a sample to see what the filters do with it.</p>
            )
          ) : (
            rows.map((row) => (
              <section key={row.title} className={styles.row}>
                <h2>
                  <SeriesName kind={row.kind}>{row.title}</SeriesName>
                </h2>
                <ChartFrame caption={row.caption}>
                  <div className={styles.maps}>
                    {Array.from({ length: row.values.length / CELLS }, (_, i) => (
                      <FeatureMap
                        key={i}
                        values={row.values.subarray(i * CELLS, (i + 1) * CELLS)}
                        label={row.label(i)}
                        min={row.min}
                        cell={cell}
                      />
                    ))}
                  </div>
                </ChartFrame>
              </section>
            ))
          )}
        </div>
      </div>
    </>
  )
}
