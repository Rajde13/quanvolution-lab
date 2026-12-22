import { PIXEL_NAMES, piAngle } from '../../lib/format'
import type { CircuitSpec } from '../../quantum/spec'

export type Stage = 'encode' | 'entangle' | 'measure'

/** Steps: 0 = encoding, 1..n = gates, n + 1 = measurement. */
export function stageOf(step: number, spec: CircuitSpec): Stage {
  if (step === 0) return 'encode'
  return step > spec.ops.length ? 'measure' : 'entangle'
}

/** `drawn`: the 3D view is there, so the text may point at it. */
export function describeStep(step: number, spec: CircuitSpec, drawn: boolean): { title: string; text: string } {
  const say = (always: string, picture: string) => (drawn ? `${always} ${picture}` : always)
  const n = spec.ops.length
  const stage = stageOf(step, spec)
  if (stage === 'encode')
    return {
      title: 'Load the pixels',
      text: say(
        'Each pixel turns its own qubit: a brightness of x becomes the rotation RY(xπ).',
        'Black leaves the arrow pointing up, white turns it all the way down, and greys land in between.',
      ),
    }
  if (stage === 'measure')
    return {
      title: 'Measure all four qubits',
      text: say(
        'Each qubit gives 0 or 1. Its average, from +1 (always 0) to −1 (always 1), becomes one output pixel.',
        'That is the height of its arrow. The plates run every patch: the taller a block, the further its output is from what black pixels give.',
      ),
    }
  const op = spec.ops[step - 1]
  const title = `Gate ${step} of ${n}: ${op.gate}`
  const name = (w: number) => PIXEL_NAMES[w]
  if (op.gate === 'CNOT')
    return {
      title,
      text: say(
        `Flips the ${name(op.wires[1])} qubit whenever the ${name(op.wires[0])} qubit is 1. This can tie the two together.`,
        'An arrow that gets shorter now shares part of its state with other qubits; one that gets longer has been partly untied.',
      ),
    }
  return {
    title,
    text: say(
      `Turns the ${name(op.wires[0])} qubit by ${piAngle(op.param!)}. The seed picked this gate and angle at random; they stay the same for every patch.`,
      'The arrow turns about the thin line; if it lies along that line, it stays put.',
    ),
  }
}
