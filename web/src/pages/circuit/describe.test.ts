import { expect, it } from 'vitest'
import { circuitSpecs } from '../../quantum/spec'
import { describeStep } from './describe'

it('points at the picture only when there is one', () => {
  const [spec] = circuitSpecs(7, 1, 1, 'ring')
  for (let step = 0; step <= spec.ops.length + 1; step++) {
    expect(describeStep(step, spec, true).text).toMatch(/arrow|plates/)
    expect(describeStep(step, spec, false).text).not.toMatch(/arrow|plate|block|thin line/)
  }
})
