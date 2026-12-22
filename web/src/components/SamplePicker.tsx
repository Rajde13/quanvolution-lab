import type { Dataset, Sample, Samples } from '../model/samples'
import { PixelGrid } from './PixelGrid'
import styles from './SamplePicker.module.css'
import { Toggle } from './Toggle'

const DATASETS: { value: Dataset; label: string }[] = [
  { value: 'mnist', label: 'Digits' },
  { value: 'fashion', label: 'Clothes' },
]

interface Props {
  samples?: Samples
  failed: boolean
  dataset: Dataset
  onDataset: (dataset: Dataset) => void
  /** The picked image, if the current one is a sample. */
  picked?: Sample
  onPick: (sample: Sample) => void
}

export function SamplePicker({ samples, failed, dataset, onDataset, picked, onPick }: Props) {
  return (
    <div className={styles.picker}>
      <Toggle label="Samples" value={dataset} options={DATASETS} onChange={onDataset} />
      {samples ? (
        <ul className={styles.list}>
          {samples[dataset].map((s) => (
            <li key={s.label}>
              <button type="button" aria-label={s.label} aria-pressed={s === picked} onClick={() => onPick(s)}>
                <PixelGrid values={s.image} side={28} label="" />
              </button>
            </li>
          ))}
        </ul>
      ) : (
        !failed && <p role="status">Loading samples…</p>
      )}
      {failed && (
        <p role="alert" className={styles.error}>
          The samples did not load. Everything else on this page still works.
        </p>
      )}
      {picked && <p>Selected: {picked.label}</p>}
    </div>
  )
}
