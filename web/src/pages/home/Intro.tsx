import { useMemo, useRef, useState } from 'react'
import { Button, ButtonLink } from '../../components/Button'
import type { Samples } from '../../model/samples'
import { blochVectors, run } from '../../quantum/sim'
import { circuitSpecs } from '../../quantum/spec'
import { SceneCanvas } from '../../scene/SceneCanvas'
import { reactions } from '../../scene/reactions'
import type { Placing, Vec } from '../../scene/scene'
import styles from './Intro.module.css'
import { START, STILL, momentAt } from './timeline'

const SPECS = circuitSpecs(7, 1, 1, 'ring')
// right of the words on a wide screen, above them on a narrow one
const WIDE: Placing = { shift: [0.42, 0.03], room: [0.63, 0.97] }
const NARROW: Placing = { shift: [0, 0.42], room: [1.1, 0.5] }
const pick = ({ mnist, fashion }: Samples) => [mnist[3], fashion[9], mnist[8], fashion[8], mnist[5], fashion[0]]

/** Where each qubit's arrow points after the circuit, for all 196 patches. */
const arrows = (image: Float32Array) =>
  Array.from({ length: 196 }, (_, cell) => {
    const top = Math.floor(cell / 14) * 56 + (cell % 14) * 2
    return blochVectors(run(SPECS[0], [image[top], image[top + 1], image[top + 28], image[top + 29]]))
  })

const BLANK = Array<number>(784).fill(0)

/** The first screen: the name of the project over its own data, computed and drawn live. */
export function Intro({ samples, failed }: { samples?: Samples; failed: boolean }) {
  const clock = useRef<number>(undefined)
  const [playing, setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [shown, setShown] = useState(0)
  const [broken, setBroken] = useState(false)
  const wordsOnly = failed || broken // no images or no WebGL: the name and the way in still stand
  const pictures = useMemo(
    () =>
      samples &&
      pick(samples).map(({ label, image }) => ({
        label,
        image,
        outputs: reactions(image, SPECS[0]),
        arrows: arrows(image),
      })),
    [samples],
  )

  const frame = useMemo(() => {
    if (!pictures) return
    return (elapsed: number) => {
      clock.current = (clock.current ?? (playing ? START : STILL)) + (playing ? elapsed : 0)
      const ms = clock.current
      const { picture, blend, window: cell, progress, rise } = momentAt(ms)
      setShown(picture)
      const now = pictures[picture % pictures.length]
      const before = picture ? pictures[(picture - 1) % pictures.length] : { image: BLANK, outputs: BLANK }
      const [from, to] = [Math.floor(progress), Math.ceil(progress)].map((c) => now.arrows[c])
      return {
        image: now.image.map((v, i) => before.image[i] * (1 - blend) + v * blend),
        outputs: now.outputs.map((v, i) => (blend < 1 ? (1 - blend) * before.outputs[i] : rise(i % 196) * v)),
        cell,
        // between two patches the arrows swing from one state to the next
        arrows: from.map((v, q) => v.map((x, k) => x + (to[q][k] - x) * (progress % 1))),
        inbound: 1,
        outbound: 1,
        glow: [0, 0, 0, 0],
        marks: [],
        seconds: ms / 1000,
        camera: { target: [0, 0, 0] as Vec, reach: 33, turn: 0.42 + 0.3 * Math.sin(ms / 6500), tip: 0.66 },
        wide: WIDE,
        narrow: NARROW,
        moving: playing,
      }
    }
  }, [pictures, playing])

  return (
    <section className={styles.intro} data-theme="night" data-bleed>
      <title>Quanvolution Lab</title>
      {!wordsOnly && (
        <SceneCanvas
          frame={frame}
          onFail={setBroken}
          className={styles.scene}
          label="An image built from blocks. A window of two by two pixels moves across it and drives four spheres, one per qubit, each with an arrow for its state. Underneath, four smaller block pictures rise: how strongly the four outputs react."
        />
      )}
      <div className={styles.words}>
        <h1>Quanvolution Lab</h1>
        <p>Four-qubit circuits used as image filters, and tested against classical ones.</p>
        <ButtonLink variant="primary" to="/playground">
          Open the playground
        </ButtonLink>
      </div>
      {!wordsOnly && (
        <div className={styles.legend}>
          <p>
            {pictures && `Top: a test image, “${pictures[shown % pictures.length].label}”. `}
            Middle: the four qubits of a quantum filter. Bottom: how strongly its outputs react. Drag, or use the arrow keys, to turn it.
          </p>
          <Button onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</Button>
        </div>
      )}
    </section>
  )
}
