import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { REPO_URL } from '../../components/AppShell'
import { ChartFrame } from '../../components/ChartFrame'
import { LineChart } from '../../components/LineChart'
import { PageHeader } from '../../components/PageHeader'
import { SplitSection } from '../../components/SplitSection'
import { FILTERS, num } from '../../lib/format'
import { N_RUNS, N_TUNING_RUNS } from '../../model/results'
import styles from './AboutPage.module.css'
import { BRIGHTNESS, reactions } from './reaction'

const RULES: [string, string][] = [
  [
    'The same pictures',
    'Every filter saw the same handwritten digits and pictures of clothes: up to 54,000 to learn from and 6,000 to choose settings and decide when to stop. The final scores come from 10,000 other pictures, used for nothing else.',
  ],
  [
    'The same classifier',
    'Only the filter changes. Its output goes to a small network or to a single layer, built and trained the same way each time.',
  ],
  [
    'Settings of its own',
    'A learning rate that suits one filter can hold back another. So each filter got the best of six settings, chosen without the final pictures.',
  ],
  [
    'Five random starts',
    'Every result is an average over five runs. All filters used the same five random starts, and differences are taken between runs that share one.',
  ],
]

const LIMITS = [
  'No quantum computer was used. Everything is simulated, and the noise is a simple model of the errors a real one makes.',
  'Four qubits are described by 16 numbers, which any computer can follow exactly. The experiments compare accuracy and say nothing about speed.',
  'The pictures are small and grey, and the classifiers are small too. Larger circuits, other ways to load the pixels or data from quantum experiments could behave differently.',
  'Five runs cannot reveal small differences. With this many comparisons, a few may also look clear by chance.',
  'The settings were chosen with one filter and all training pictures. The experiments with more filters, noise or fewer pictures reused them.',
]

const SOURCES: { text: string; url: string; note: string }[] = [
  {
    text: 'Henderson, Shakya, Pradhan and Cook (2020). Quanvolutional neural networks: powering image recognition with quantum circuits. Quantum Machine Intelligence 2, 2.',
    url: 'https://doi.org/10.1007/s42484-020-00012-y',
    note: 'The paper that introduced the filter tested here.',
  },
  {
    text: 'Schuld, Sweke and Meyer (2021). The effect of data encoding on the expressive power of variational quantum machine learning models. Physical Review A 103, 032430.',
    url: 'https://arxiv.org/abs/2008.08605',
    note: 'Why the output of such a circuit is a sum of waves.',
  },
  {
    text: 'Bowles, Ahmed and Schuld (2024). Better than classical? The subtle art of benchmarking quantum machine learning models.',
    url: 'https://arxiv.org/abs/2403.07059',
    note: 'A much larger comparison. Classical models did better overall there too, and removing the links between qubits often did no harm.',
  },
  {
    text: 'LeCun, Bottou, Bengio and Haffner (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE 86, 2278–2324.',
    url: 'https://doi.org/10.1109/5.726791',
    note: 'The handwritten digits (MNIST).',
  },
  {
    text: 'Xiao, Rasul and Vollgraf (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms.',
    url: 'https://arxiv.org/abs/1708.07747',
    note: 'The pictures of clothes. Copyright 2017 Zalando SE, MIT License.',
  },
  {
    text: 'Bergholm and others (2018). PennyLane: automatic differentiation of hybrid quantum-classical computations.',
    url: 'https://arxiv.org/abs/1811.04968',
    note: 'The quantum library used to check the simulators.',
  },
]

const FIGURE = ['raw', 'c_random', 'q_random'] as const

export function AboutPage() {
  const lines = reactions()
  return (
    <>
      <PageHeader title="About">
        This project compares a quantum image filter with classical ones under the same conditions, and lets you take it
        apart. Here is how it works, how the comparison was run and what it leaves open.
      </PageHeader>

      <SplitSection title="What the filter computes">
        <div className={styles.prose}>
          <p>
            The filter reads a picture in blocks of 2 × 2 pixels. Each pixel <V>x</V>, from 0 for black to 1 for white,
            turns a qubit of its own by an angle of π<V>x</V>. A few gates then mix the four qubits, and the average
            measurement of each one, between −1 and 1, becomes a pixel of a new picture. You can{' '}
            <Link to="/circuit">step through it gate by gate</Link>.
          </p>
          <p>Written out, the outputs are made of waves. Without links between the qubits, each follows a single pixel:</p>
          <p className={styles.formula}>
            <V>z</V> = <V>a</V> cos(π<V>x</V>) + <V>b</V> sin(π<V>x</V>)
          </p>
          <p>
            Links multiply the waves of different pixels. Each pixel can add a factor of 1, cos(π<V>x</V>) or sin(π
            <V>x</V>), so an output is a weighted sum of at most 81 such products: three choices for each of four pixels.
            The gates only decide the weights.
          </p>
          <p>The random classical filter is a close relative that needs no circuit. Its weights are random numbers:</p>
          <p className={styles.formula}>
            <V>z</V> = cos(
            {[1, 2, 3, 4].map((i) => (
              <span key={i}>
                <V>w</V>
                <sub>{i}</sub>
                <V>x</V>
                <sub>{i}</sub> +{' '}
              </span>
            ))}
            <V>b</V>)
          </p>
          <div className={styles.figure}>
            <ChartFrame caption="One output of each filter while the top-left pixel of a block goes from black to white and the other three stay the same. Both random filters bend the straight line of the raw pixel into part of a wave.">
              <LineChart
                x={BRIGHTNESS.map((v) => ({ at: v, name: `Brightness ${num(v)}`, label: v % 0.5 ? undefined : num(v, 1) }))}
                xTitle="Brightness of the top-left pixel"
                yTitle="Output"
                unit="number"
                series={FIGURE.map((f) => ({
                  name: FILTERS[f].name,
                  tone: FILTERS[f].kind,
                  hollow: f !== 'raw',
                  points: lines[f].map((mean) => ({ mean })),
                }))}
              />
            </ChartFrame>
          </div>
        </div>
      </SplitSection>

      <SplitSection title="How the comparison was kept fair">
        <dl className={styles.facts}>
          {RULES.map(([rule, why]) => (
            <div key={rule}>
              <dt>{rule}</dt>
              <dd>{why}</dd>
            </div>
          ))}
        </dl>
      </SplitSection>

      <SplitSection title="What it cannot show">
        <div className={styles.prose}>
          {LIMITS.map((limit) => (
            <p key={limit}>{limit}</p>
          ))}
        </div>
      </SplitSection>

      <SplitSection title="How it was built">
        <div className={styles.prose}>
          <p>
            Made by Rajdeep Deb. The experiments use a simulator written for this project in PyTorch, and tests compare
            it with PennyLane, a widely used quantum library. The {N_RUNS} runs behind{' '}
            <Link to="/results">the results</Link>, and {N_TUNING_RUNS} more to choose the settings, ran on Google Colab.
          </p>
          <p>
            The filters and classifiers you try on this site run in your browser. Tests check that they give the same
            numbers as the Python code. All of it is in <a href={REPO_URL}>the repository on GitHub</a>.
          </p>
        </div>
      </SplitSection>

      <SplitSection title="Sources">
        <ul className={styles.sources}>
          {SOURCES.map(({ text, url, note }) => (
            <li key={url}>
              <p>
                <a href={url}>{text}</a>
              </p>
              <p>{note}</p>
            </li>
          ))}
        </ul>
      </SplitSection>
    </>
  )
}

/** A variable in a formula. */
const V = ({ children }: { children: ReactNode }) => <var>{children}</var>
