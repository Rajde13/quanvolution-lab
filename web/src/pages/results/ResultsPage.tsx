import { useState, type ReactNode } from 'react'
import summaryUrl from '../../../../results/summary.csv?url'
import { ChartFrame } from '../../components/ChartFrame'
import { CircuitDiagram } from '../../components/CircuitDiagram'
import { IntervalPlot } from '../../components/IntervalPlot'
import { LineChart, type Series } from '../../components/LineChart'
import { PageHeader } from '../../components/PageHeader'
import { Select } from '../../components/Select'
import { SeriesName } from '../../components/SeriesName'
import { SplitSection } from '../../components/SplitSection'
import { Toggle } from '../../components/Toggle'
import { DATASET_OPTIONS, FILTERS, num } from '../../lib/format'
import type { Frontend } from '../../model/classifier'
import {
  FRONTENDS,
  N_RUNS,
  N_TUNING_RUNS,
  SIZES,
  accuracy,
  accuracyAt,
  difference,
  gapAt,
  learningCurve,
  linking,
  trainedCircuit,
  training,
  underNoise,
  unlinked,
  type Head,
} from '../../model/results'
import type { Dataset } from '../../model/samples'
import { circuitSpecs } from '../../quantum/spec'
import styles from './ResultsPage.module.css'

const HEADS: { value: Head; label: string }[] = [
  { value: 'cnn', label: 'Small network' },
  { value: 'linear', label: 'Single layer' },
]
const PAIRS: { a: Frontend; b: Frontend; label: string }[] = [
  { a: 'q_random', b: 'raw', label: 'Quantum random minus raw pixels' },
  { a: 'q_random', b: 'c_random', label: 'Quantum random minus classical random' },
  { a: 'q_trainable', b: 'c_learned', label: 'Quantum learned minus classical learned' },
]
const DESIGNS = [1, 2, 4].flatMap((filters) =>
  (['ring', 'all'] as const).map((links) => ({
    filters,
    links,
    label: `${filters === 1 ? '1 filter' : `${filters} filters`}, ${links === 'ring' ? 'linked in a ring' : 'all pairs linked'}`,
  })),
)
type TrainedOn = 'p=0,r=0,shots=inf' | 'p=0,r=0,shots=64' | 'p=0.01,r=0,shots=inf'
const TRAINED_ON: { value: TrainedOn; label: string }[] = [
  { value: 'p=0,r=0,shots=inf', label: 'None' },
  { value: 'p=0,r=0,shots=64', label: '64 measurements' },
  { value: 'p=0.01,r=0,shots=inf', label: '1% gate errors' },
]
const SHOTS = [16, 64, 256, 1024, undefined]
const PASSES = 30

/** The four filters that are not raw pixels, in their fixed colours; the random ones are hollow and dashed. */
const lines = (points: (f: Frontend) => Series['points']): Series[] =>
  FRONTENDS.filter((f) => f !== 'raw').map((f) => ({
    name: FILTERS[f].name,
    tone: FILTERS[f].kind,
    hollow: f.endsWith('random'),
    points: points(f),
  }))

const angles = (spec: { ops: { param?: number }[] }) => spec.ops.flatMap((op) => op.param ?? [])

export function ResultsPage() {
  const [dataset, setDataset] = useState<Dataset>('mnist')
  const [head, setHead] = useState<Head>('cnn')
  const [trainedOn, setTrainedOn] = useState<TrainedOn>('p=0,r=0,shots=inf')

  const raw = (size: number) => num(accuracyAt(size, dataset, 'raw').mean, 1)
  const [start] = circuitSpecs(0, 1, 1, 'ring')
  const learned = trainedCircuit(dataset, 0)
  const turns = angles(learned).map((a, i) => Math.abs(a - angles(start)[i]) / Math.PI)

  return (
    <>
      <PageHeader title="Results">
        A quantum filter was never the best choice. These five experiments, {N_RUNS} training runs in all, show by how
        much it fell short and what made a difference.
      </PageHeader>

      <div className={styles.controls}>
        <Toggle label="Pictures" value={dataset} options={DATASET_OPTIONS} onChange={setDataset} />
      </div>

      <Finding
        title="The quantum filters never came out on top"
        text={
          <>
            <p>
              The same classifier reads the output of every filter, so the filter is the only thing that differs. With a
              small network as the classifier, the raw pixels did best, and no filter was needed at all.
            </p>
            <p>
              The fairest rival of a random quantum filter is a random classical one. The quantum filter scored a little
              lower, but by too little for five runs to settle. The learned quantum filter fell behind the learned
              classical one.
            </p>
            <p>
              With a single layer as the classifier, filters earn their place: both learned ones average higher than
              the raw pixels, the quantum one included. The classical one leads.
            </p>
            <Toggle label="Classifier" value={head} options={HEADS} onChange={setHead} />
          </>
        }
      >
        <ChartFrame caption="Correct answers on 10,000 test pictures, averaged over five runs. The lines are 95% intervals: how far the average could move with other random starts.">
          <IntervalPlot
            unit="percent"
            rows={FRONTENDS.map((f) => ({
              id: f,
              label: <SeriesName kind={FILTERS[f].kind}>{FILTERS[f].name}</SeriesName>,
              kind: FILTERS[f].kind,
              ...accuracy(dataset, head, f),
            }))}
          />
        </ChartFrame>
        <ChartFrame caption="The same results as differences, in percentage points, between runs that share a random start. Where a line crosses zero, five runs cannot tell the two apart.">
          <IntervalPlot
            unit="points"
            rows={PAIRS.map(({ a, b, label }) => ({ id: label, label, ...difference(dataset, head, a, b) }))}
          />
        </ChartFrame>
      </Finding>

      <Finding
        title="Fewer training pictures did not help them"
        text={
          <>
            <p>
              One hope for quantum models is that they need fewer examples. Here both quantum filters stayed behind the
              raw pixels at every size, from 100 pictures to all 54,000, and the interval of every one of those gaps
              stays below zero.
            </p>
            <p>At no size could the runs tell the random quantum filter from the random classical one.</p>
          </>
        }
      >
        <ChartFrame
          caption={`How far each filter is from the raw pixels, which get ${raw(100)}% right after 100 training pictures and ${raw(54000)}% after 54,000. Averages over five runs, with the small network.`}
        >
          <LineChart
            x={SIZES.map((n) => ({
              at: Math.log(n / 100) / Math.log(540),
              name: `${n.toLocaleString('en')} pictures`,
              label: n.toLocaleString('en'),
            }))}
            xTitle="Training pictures"
            yTitle="Percentage points above or below raw pixels"
            unit="points"
            zero="Raw pixels"
            series={lines((f) => SIZES.map((n) => gapAt(n, dataset, f, 'raw')))}
          />
        </ChartFrame>
      </Finding>

      <Finding
        title="With one filter, linking the qubits hurt"
        text={
          <>
            <p>
              Links between qubits are what make the circuit truly quantum. Without them each output depends on a single
              pixel, and a pocket calculator could work it out.
            </p>
            <p>
              With one filter, the circuits without links were the more accurate ones. With four filters side by side,
              the difference is too small to see in five runs.
            </p>
            <p>
              On clothes, one filter without links even did slightly better than one random classical filter, by{' '}
              {num(unlinked('fashion', 1).mean, 1)} points. That did not hold for digits or for more filters.
            </p>
          </>
        }
      >
        <ChartFrame caption="Circuits with linked qubits minus circuits without, in percentage points. Each is an average over circuits of 1, 2, 4 and 8 layers and five runs, with 95% intervals.">
          <IntervalPlot
            unit="points"
            rows={DESIGNS.map(({ filters, links, label }) => ({ id: label, label, ...linking(dataset, filters, links) }))}
          />
        </ChartFrame>
      </Finding>

      <Finding
        title="Training the circuit closed part of the gap at best"
        text={
          <>
            <p>
              The angles of the gates can be learned along with the classifier. This raised the average, though on
              digits by too little for five runs to be sure. A learned classical filter still scored higher on average.
            </p>
            <p>
              Training changes only the angles. In the run shown here, no gate turned by more than{' '}
              {num(Math.max(...turns))}π.
            </p>
          </>
        }
      >
        <ChartFrame caption="The learned quantum filter compared on test pictures, in percentage points, with 95% intervals. The classifier here is a single layer, so that the filter has to do the work.">
          <IntervalPlot
            unit="points"
            rows={[
              { id: 'random', label: 'Quantum learned minus quantum random', ...training(dataset, 'q_random') },
              { id: 'classical', label: 'Quantum learned minus classical learned', ...training(dataset, 'c_learned') },
            ]}
          />
        </ChartFrame>
        <ChartFrame caption="Best score so far on 6,000 pictures set aside to check progress, averaged over five runs. A run stops once it no longer improves, and its best score carries on.">
          <LineChart
            x={Array.from({ length: PASSES }, (_, i) => ({
              at: i / (PASSES - 1),
              name: `Pass ${i + 1}`,
              label: i === 0 || (i + 1) % 10 === 0 ? String(i + 1) : undefined,
            }))}
            xTitle="Passes through the training pictures"
            yTitle="Correct answers"
            unit="percent"
            series={lines((f) => learningCurve(dataset, f, PASSES).map((mean) => ({ mean })))}
          />
        </ChartFrame>
        <ChartFrame caption="The circuit of one run, before training (above) and after it (below). Only the angles of the second column change.">
          <CircuitDiagram spec={start} patch={EXAMPLE} step={Infinity} />
          <CircuitDiagram spec={learned} patch={EXAMPLE} step={Infinity} />
        </ChartFrame>
      </Finding>

      <Finding
        title="64 measurements were nearly enough"
        text={
          <>
            <p>
              A real quantum computer measures each circuit many times and takes the average, and its gates make errors.
              This experiment used digits only, with 10,000 training pictures.
            </p>
            <p>
              Without gate errors, 64 measurements cost less than one percentage point. With 16 measurements and 5% gate
              errors, the classifier broke down. Training it with 1% gate errors won back a few of the lost points, not
              most of them.
            </p>
            <Select label="Noise during training" value={trainedOn} options={TRAINED_ON} onChange={setTrainedOn} />
          </>
        }
      >
        <ChartFrame caption="Correct answers of the random quantum filter with the small network, averaged over five runs. A gate error is a random flip of the qubit right after a gate.">
          <LineChart
            x={SHOTS.map((shots, i) => ({
              at: i / (SHOTS.length - 1),
              name: shots ? `${shots.toLocaleString('en')} measurements` : 'Exact averages',
              label: shots ? shots.toLocaleString('en') : 'Exact',
            }))}
            xTitle="Measurements per circuit"
            yTitle="Correct answers"
            unit="percent"
            series={[
              { name: 'No gate errors', tone: 'quantum' as const, hollow: true, error: 0 },
              { name: '1% gate errors', tone: 'quantum2' as const, error: 0.01 },
              { name: '5% gate errors', tone: 'quantum3' as const, error: 0.05 },
            ].map(({ error, ...line }) => ({ ...line, points: SHOTS.map((shots) => underNoise(trainedOn, error, shots)) }))}
          />
        </ChartFrame>
      </Finding>

      <section className={styles.end}>
        <h2>All the numbers</h2>
        <p>
          The test accuracy of every setting, with its interval, is in{' '}
          <a href={summaryUrl} download="quanvolution-lab-results.csv">
            one table (CSV)
          </a>
          . Each filter got its own learning rate, chosen in {N_TUNING_RUNS} further runs with a separate random start.
        </p>
      </section>
    </>
  )
}

const EXAMPLE = [0.9, 0.35, 0.1, 0.7]

/** One finding: its text beside its charts. */
const Finding = ({ title, text, children }: { title: string; text: ReactNode; children: ReactNode }) => (
  <SplitSection title={title} text={text}>
    <div className={styles.charts}>{children}</div>
  </SplitSection>
)
