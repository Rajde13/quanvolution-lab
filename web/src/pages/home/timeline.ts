/** The intro's clock: for each picture it morphs in, a window sweeps it, and the result stands for a while. */
const CELLS = 14 * 14
const MORPH = 1000
const PER_CELL = 60
const RISE = 450
const HOLD = 3500
export const CYCLE = MORPH + CELLS * PER_CELL + HOLD

export interface Moment {
  /** Counts up; the caller wraps it around its list of pictures. */
  picture: number
  /** 0 = still the previous picture, 1 = fully this one. */
  blend: number
  /** The patch under the window, or -1 while no window is out. */
  window: number
  /** The same as a running number, 0 to 195, that also moves between patches and rests at either end. */
  progress: number
  /** How far each output cell has risen, 0 to 1. */
  rise: (cell: number) => number
}

const ease = (t: number) => {
  const x = Math.min(1, Math.max(0, t))
  return x * x * (3 - 2 * x)
}

export function momentAt(ms: number): Moment {
  const at = (ms % CYCLE) - MORPH
  const cell = Math.floor(at / PER_CELL)
  return {
    picture: Math.floor(ms / CYCLE),
    blend: ease(at / MORPH + 1),
    progress: Math.min(CELLS - 1, Math.max(0, at / PER_CELL)),
    window: at >= 0 && cell < CELLS ? cell : -1,
    rise: (c) => ease((at - c * PER_CELL) / RISE),
  }
}

/** Where the clock starts: the first picture is there and its outputs are already growing. */
export const START = MORPH + 0.4 * CELLS * PER_CELL

/** A finished picture, for visitors who asked for no motion. */
export const STILL = CYCLE - HOLD / 2
