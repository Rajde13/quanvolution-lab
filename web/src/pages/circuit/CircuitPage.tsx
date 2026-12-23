import { useDeferredValue, useMemo, useState } from 'react'
import { API_URL } from '../../api/client'
import { Button } from '../../components/Button'
import { Callout } from '../../components/Callout'
import { ChartFrame } from '../../components/ChartFrame'
import { CircuitDiagram } from '../../components/CircuitDiagram'
import { DrawCanvas } from '../../components/DrawCanvas'
import { ExpvalMeters } from '../../components/ExpvalMeters'
import { PageHeader } from '../../components/PageHeader'
import { PatchEditor } from '../../components/PixelGrid'
import { SamplePicker } from '../../components/SamplePicker'
import { Select } from '../../components/Select'
import { Slider } from '../../components/Slider'
import { StateBars } from '../../components/StateBars'
import { Toggle } from '../../components/Toggle'
import { ENTANGLER_OPTIONS, layers, num, place } from '../../lib/format'
import { useSamples, type Dataset, type Sample } from '../../model/samples'
import { expvalsFromProbs, meyerWallach, probabilities, runSteps } from '../../quantum/sim'
import { circuitSpecs, type Entangler } from '../../quantum/spec'
import { reactions } from '../../scene/reactions'
import styles from './CircuitPage.module.css'
import { PennyLaneCheck } from './PennyLaneCheck'
import { WalkView } from './WalkView'
import { describeStep, stageOf, type Stage } from './describe'

const STAGES: { value: Stage; label: string }[] = [
  { value: 'encode', label: '1. Encode' },
  { value: 'entangle', label: '2. Entangle' },
  { value: 'measure', label: '3. Measure' },
]

/** The four pixels of a patch, as places in the 28 x 28 image. */
const pixelsOf = (cell: number) => {
  const top = Math.floor(cell / 14) * 56 + (cell % 14) * 2
  return [top, top + 1, top + 28, top + 29]
}

/** The patch whose four pixels differ the most: the one where the qubits have the most to show. */
function liveliest(image: Float32Array): number {
  let best = 0
  let most = -1
  for (let cell = 0; cell < 196; cell++) {
    const patch = pixelsOf(cell).map((at) => image[at])
    const mean = patch.reduce((sum, v) => sum + v) / 4
    const spread = patch.reduce((sum, v) => sum + (v - mean) ** 2, 0)
    if (spread > most) [best, most] = [cell, spread]
  }
  return best
}

const START_CELL = 33
const BLANK = new Float32Array(784)
/** Something to walk through before the samples are there, or without them. */
const FEW_PIXELS = new Float32Array(784)
pixelsOf(START_CELL).forEach((at, i) => (FEW_PIXELS[at] = [0.9, 0.35, 0.1, 0.7][i]))

export function CircuitPage() {
  const { samples, failed } = useSamples()
  const [dataset, setDataset] = useState<Dataset>('mnist')
  const [picked, setPicked] = useState<Sample>()
  const [edited, setEdited] = useState<Float32Array>() // set once the visitor draws, clears or changes a pixel
  const [cell, setCell] = useState(START_CELL)
  const [flat, setFlat] = useState(false) // this browser cannot draw the 3D view
  const [seed, setSeed] = useState(7)
  const [depth, setDepth] = useState(1)
  const [entangler, setEntangler] = useState<Entangler>('ring')
  const [step, setStep] = useState(0) // Infinity: measured, however long the circuit is

  const spec = useMemo(() => circuitSpecs(seed, 1, depth, entangler)[0], [seed, depth, entangler])
  const sample = edited ? undefined : (picked ?? samples?.mnist[3])
  const image = edited ?? sample?.image ?? FEW_PIXELS
  const empty = image.every((v) => v === 0)
  const input = useDeferredValue(image) // running every patch takes a few milliseconds; the pen stays ahead of it
  const outputs = useMemo(() => reactions(input, spec), [input, spec])
  const target = useMemo(
    () => ({ image, outputs, patch: pixelsOf(cell).map((at) => image[at]) }),
    [image, outputs, cell],
  )
  const { patch } = target
  const states = useMemo(() => runSteps(spec, patch), [spec, patch])
  const lastStep = spec.ops.length + 1
  const at = Math.min(step, lastStep)
  const state = states[Math.min(at, spec.ops.length)]
  const probs = probabilities(state)
  const averages = expvalsFromProbs(probs)
  const { title, text } = describeStep(at, spec, !flat)

  const setPatch = (values: number[]) => {
    const next = Float32Array.from(image)
    pixelsOf(cell).forEach((pixel, i) => (next[pixel] = values[i]))
    setEdited(next)
  }

  const draw = (next: Float32Array) => {
    setEdited(next)
    // a window left on black pixels would have nothing to show of the new drawing
    if (pixelsOf(cell).every((at) => next[at] === 0)) setCell(liveliest(next))
  }

  const goTo: Record<Stage, number> = { encode: 0, entangle: 1, measure: Infinity }

  return (
    <>
      <PageHeader title="Inside one filter">
        A quantum filter reads four neighbouring pixels and turns them into four new ones. Pick a spot on the image and
        follow it through, one gate at a time.
      </PageHeader>

      <section className={styles.stage} aria-label="Step through the circuit" data-theme="night" data-bleed>
        {!flat && (
          <WalkView
            spec={spec}
            target={target}
            cell={cell}
            step={at}
            onPick={setCell}
            onFail={setFlat}
          />
        )}
        <div className={styles.words}>
          <Toggle label="Stage" value={stageOf(at, spec)} options={STAGES} onChange={(s) => setStep(goTo[s])} />
          <div className={styles.explain} aria-live="polite">
            <h2>{title}</h2>
            <p>{text}</p>
          </div>
          <div className={styles.moves}>
            <Button onClick={() => setStep(at - 1)} disabled={at === 0}>
              Back
            </Button>
            <Button variant="primary" onClick={() => setStep(at + 1 === lastStep ? Infinity : at + 1)} disabled={at === lastStep}>
              Next step
            </Button>
          </div>
          <p className={styles.key}>
            {flat
              ? 'This browser cannot draw the 3D view. The circuit and the numbers below show the same steps.'
              : `Each sphere is one qubit, and the number is the height of its arrow. ${at === 0 ? 'Click or tap the image to read another spot, or draw your own below. ' : ''}Drag, or use the arrow keys, to turn the view.`}
          </p>
        </div>
      </section>

      <div className={styles.bench}>
        <section className={styles.panel}>
          <h2>The image</h2>
          <DrawCanvas image={image} onChange={draw} cell={empty ? undefined : cell} />
          <p className={styles.hint}>
            {empty ? 'Draw something or pick a sample.' : 'Draw on it with a mouse or finger. The square marks the window.'}
          </p>
          <div>
            <Button onClick={() => setEdited(BLANK)} disabled={empty}>
              Clear
            </Button>
          </div>
          <Slider label="Window position" value={cell} min={0} max={195} onChange={setCell} valueText={place(cell)} />
          <SamplePicker
            samples={samples}
            failed={failed}
            dataset={dataset}
            onDataset={setDataset}
            picked={sample}
            onPick={(s) => {
              setPicked(s)
              setEdited(undefined)
            }}
          />
        </section>

        <section className={styles.panel}>
          <h2>The circuit</h2>
          <ChartFrame caption="Time runs left to right. The small square at the start of each line shows which pixel it carries.">
            <CircuitDiagram spec={spec} patch={patch} step={at} />
          </ChartFrame>
          <div className={styles.settings}>
            <Slider label="Seed" value={seed} min={0} max={99} onChange={setSeed} />
            <Slider label="Depth" value={depth} min={1} max={4} onChange={setDepth} valueText={layers(depth)} />
            <Select label="Links between qubits" value={entangler} options={ENTANGLER_OPTIONS} onChange={setEntangler} />
          </div>
          <PatchEditor values={patch} onChange={setPatch} />
          <p className={styles.hint}>The four pixels the circuit reads. Drag across one to change its brightness.</p>
        </section>

        <section className={styles.panel}>
          <h2>What comes out</h2>
          <ChartFrame
            caption={
              at === lastStep
                ? 'The four output pixels: −1 is black, +1 is white.'
                : 'What the four output pixels would be if you measured at this step.'
            }
          >
            <ExpvalMeters expvals={averages} />
          </ChartFrame>
          <ChartFrame
            caption={`Chance of each result, one digit per qubit. Entanglement at this step: ${num(meyerWallach(state))} out of 1.`}
          >
            <StateBars probs={probs} />
          </ChartFrame>
        </section>
      </div>

      <Callout>
        This filter never learns. It is a fixed, random way of mixing four pixels, and whether that beats a random
        classical mix is what the experiments test.
      </Callout>

      {API_URL && <PennyLaneCheck spec={spec} patch={patch} />}
    </>
  )
}
