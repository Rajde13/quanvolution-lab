/** The 3D picture: an image as a field of blocks, the four qubits that read a patch of it, and the four outputs below. */
import {
  BALL_FRAGMENT,
  BALL_VERTEX,
  BLOCK_FRAGMENT,
  BLOCK_VERTEX,
  LAYOUT,
  LINE_FRAGMENT,
  LINE_VERTEX,
  MAX_LINES,
} from './shaders'

const SIDE = 28
const PLATE = SIDE * SIDE
const CELLS = 14 * 14
const FOV = 0.72

export type Vec = [number, number, number]
const add = (a: readonly number[], b: readonly number[]): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const WHITE = [1, 0.98, 0.94]
const TEAL = [0.22, 1, 0.82]

/** Bloch coordinates in world space: z is up, and y points away so that turns go the right way round. */
const fromBloch = (v: readonly number[]): Vec => [v[0] * LAYOUT.radius, v[2] * LAYOUT.radius, -v[1] * LAYOUT.radius]

/** A box without its bottom: corner and normal per vertex; x and z run from -1 to 1, y from 0 to 1. */
function box(): Float32Array {
  const out: number[] = []
  const face = (n: number[], quad: number[][]) => {
    for (const i of [0, 1, 2, 0, 2, 3]) out.push(...quad[i], ...n)
  }
  face([0, 1, 0], [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]]) // prettier-ignore
  face([0, 0, 1], [[-1, 0, 1], [1, 0, 1], [1, 1, 1], [-1, 1, 1]]) // prettier-ignore
  face([0, 0, -1], [[1, 0, -1], [-1, 0, -1], [-1, 1, -1], [1, 1, -1]]) // prettier-ignore
  face([1, 0, 0], [[1, 0, 1], [1, 0, -1], [1, 1, -1], [1, 1, 1]]) // prettier-ignore
  face([-1, 0, 0], [[-1, 0, -1], [-1, 0, 1], [-1, 1, 1], [-1, 1, -1]]) // prettier-ignore
  return new Float32Array(out)
}

export interface Camera {
  target: Vec
  /** Half the height of what must fit in the picture. */
  reach: number
  turn: number
  tip: number
}

/** Where the object goes in the frame: its centre, from -1 to 1, and the share of width and height it may fill. */
export interface Placing {
  shift: [number, number]
  room: [number, number]
}

function cameraAt({ target, turn, tip }: Camera, distance: number, aspect: number) {
  const f = 1 / Math.tan(FOV / 2)
  const [near, far] = [Math.max(1, distance - 70), distance + 90]
  const [c, s, ct, st] = [Math.cos(turn), Math.sin(turn), Math.cos(tip), Math.sin(tip)]
  const a = (near + far) / (near - far)
  const b = (2 * near * far) / (near - far)
  const right: Vec = [c, 0, s]
  const up: Vec = [st * s, ct, -st * c]
  const out: Vec = [-ct * s, st, ct * c]
  const matrix = new Float32Array(16) // column-major
  for (let i = 0; i < 3; i++) {
    matrix[4 * i] = (f / aspect) * right[i]
    matrix[4 * i + 1] = f * up[i]
    matrix[4 * i + 2] = a * out[i]
    matrix[4 * i + 3] = -out[i]
  }
  for (let row = 0; row < 4; row++)
    matrix[12 + row] = -(matrix[row] * target[0] + matrix[4 + row] * target[1] + matrix[8 + row] * target[2])
  matrix[14] += -a * distance + b
  matrix[15] += distance
  return { matrix, right, up, out, distance, eye: add(target, out.map((v) => v * distance)), focal: [f / aspect, f] }
}

export interface Mark {
  qubit: number
  /** Points in Bloch coordinates, joined by lines. */
  points: number[][]
  look: 'axis' | 'path'
}

/** Everything one picture shows. */
export interface Frame {
  /** 28 x 28 brightness values, 0 to 1. */
  image: ArrayLike<number>
  /** Block heights of the four 14 x 14 outputs, one after the other, 0 to 1. */
  outputs: ArrayLike<number>
  /** Which of the 196 patches is read, or -1 for none. */
  cell: number
  /** Each qubit's Bloch vector. */
  arrows: number[][]
  /** Brightness of the light from the pixels to the qubits and from the qubits to the outputs, 0 to 1. */
  inbound: number
  outbound: number
  /** How much each qubit is lit up, 0 to 1. */
  glow: number[]
  marks: Mark[]
  /** The two qubits a gate ties together. */
  link?: { from: number; to: number; strength: number }
  seconds: number
  camera: Camera
  /** In a window at least 900 px wide, and in a narrower one. */
  wide: Placing
  narrow: Placing
}

/** Which way the visitor has turned the picture, in radians. */
export interface View {
  turn: number
  tip: number
}

function program(gl: WebGL2RenderingContext, vertex: string, fragment: string) {
  const p = gl.createProgram()
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) { // prettier-ignore
    const shader = gl.createShader(type)!
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    gl.attachShader(p, shader)
  }
  gl.bindAttribLocation(p, 0, 'corner')
  gl.bindAttribLocation(p, 1, 'normal')
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const logs = gl.getAttachedShaders(p)!.map((s) => gl.getShaderInfoLog(s))
    throw new Error(`shader: ${gl.getProgramInfoLog(p)} ${logs.join(' ')}`)
  }
  const places = new Map<string, WebGLUniformLocation | null>()
  return {
    use: () => gl.useProgram(p),
    at: (name: string) => {
      if (!places.has(name)) places.set(name, gl.getUniformLocation(p, name))
      return places.get(name)!
    },
  }
}

export interface Scene {
  /** Draws, and says where the four qubits ended up: centre and radius in CSS pixels. */
  draw: (frame: Frame, view: View) => { x: number; y: number; radius: number }[]
  /** The patch of the image at a point of the canvas, in CSS pixels, as it was last drawn. */
  pick: (x: number, y: number) => number | undefined
  /** Give the graphics memory back. */
  release: () => void
}

/** Throws when the browser has no WebGL 2 or cannot run the shaders. */
export function createScene(canvas: HTMLCanvasElement): Scene {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'low-power' })
  if (!gl) throw new Error('no WebGL 2')
  const blocks = program(gl, BLOCK_VERTEX, BLOCK_FRAGMENT)
  const lines = program(gl, LINE_VERTEX, LINE_FRAGMENT)
  const balls = program(gl, BALL_VERTEX, BALL_FRAGMENT)
  const vertices = box()
  const blockArray = gl.createVertexArray()
  gl.bindVertexArray(blockArray)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW)
  for (const i of [0, 1]) {
    gl.enableVertexAttribArray(i)
    gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12 * i)
  }
  const noArray = gl.createVertexArray() // lines and balls make their corners in the shader

  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  gl.enable(gl.DEPTH_TEST)
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
  gl.clearColor(0, 0, 0, 1)

  const narrow = window.matchMedia('(max-width: 899px)') // where the style sheets stack the words below
  const levels = new Uint8Array(2 * PLATE)
  let last: { camera: ReturnType<typeof cameraAt>; shift: [number, number] } | undefined

  const draw = (frame: Frame, view: View) => {
    const { cell } = frame
    for (let i = 0; i < PLATE; i++) {
      levels[i] = 255 * frame.image[i]
      const wire = Math.floor(i / CELLS)
      const at = (Math.floor((i % CELLS) / 14) + 14 * (wire >> 1)) * SIDE + (i % 14) + 14 * (wire % 2)
      levels[PLATE + at] = 255 * frame.outputs[i]
    }

    const scale = Math.min(2, devicePixelRatio)
    const width = Math.max(1, Math.round(canvas.clientWidth * scale))
    const height = Math.max(1, Math.round(canvas.clientHeight * scale))
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height })
    gl.viewport(0, 0, width, height)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SIDE, 2 * SIDE, 0, gl.RED, gl.UNSIGNED_BYTE, levels)

    const aspect = width / height
    const { shift, room } = narrow.matches ? frame.narrow : frame.wide
    const reach = frame.camera.reach / Math.tan(FOV / 2)
    const camera = cameraAt(
      {
        ...frame.camera,
        turn: frame.camera.turn + view.turn,
        tip: Math.min(1.45, Math.max(0.12, frame.camera.tip + view.tip)),
      },
      Math.max(reach / room[1], reach / (aspect * room[0])),
      aspect,
    )
    last = { camera, shift }
    for (const p of [blocks, lines, balls]) {
      p.use()
      gl.uniformMatrix4fv(p.at('camera'), false, camera.matrix)
      gl.uniform2fv(p.at('shift'), shift)
      gl.uniform3fv(p.at('eye'), camera.eye)
      gl.uniform1f(p.at('range'), camera.distance)
    }

    blocks.use()
    gl.uniform1i(blocks.at('patchAt'), cell)
    gl.bindVertexArray(blockArray)
    gl.enable(gl.CULL_FACE)
    gl.drawArraysInstanced(gl.TRIANGLES, 0, vertices.length / 6, 2 * PLATE)
    gl.disable(gl.CULL_FACE)

    const corners = [0, 1, 2, 3].map((q) => [q % 2, q >> 1])
    const centres = corners.map(([x, z]) =>
      add(LAYOUT.qubits, [(2 * x - 1) * LAYOUT.spread, 0, (2 * z - 1) * LAYOUT.spread]),
    )
    const tips = centres.map((centre, q) => add(centre, fromBloch(frame.arrows[q])))
    const ends: number[] = []
    const tints: number[] = []
    const line = (a: Vec, b: Vec, width: number, colour: number[], strength: number, look: 0 | 1 | 2) => {
      if (strength <= 0 || tints.length === 4 * MAX_LINES) return
      ends.push(...a, width, ...b, width)
      tints.push(...colour.map((c) => c * strength), look)
    }
    centres.forEach((centre, q) => line(centre, tips[q], 0.3, WHITE, 1, 0))
    if (cell >= 0)
      corners.forEach(([x, z], q) => {
        const [col, row] = [cell % 14, Math.floor(cell / 14)]
        const pixel = add(LAYOUT.image, [2 * col + x + 0.5 - 14, 0, 2 * row + z + 0.5 - 14])
        const tall = 0.3 + (LAYOUT.tall * levels[PLATE + (row + 14 * z) * SIDE + col + 14 * x]) / 255
        const gap = (side: number) => (2 * side - 1) * LAYOUT.gap - 14 + 14 * side + 0.5
        const output = add(LAYOUT.outputs, [col + gap(x), tall, row + gap(z)])
        line(pixel, add(centres[q], [0, LAYOUT.radius, 0]), 0.5, TEAL, frame.inbound, 1)
        line(add(centres[q], [0, -LAYOUT.radius, 0]), output, 0.5, TEAL, frame.outbound, 1)
      })
    if (frame.link) {
      const [a, b] = [centres[frame.link.from], centres[frame.link.to]]
      const along = b.map((v, k) => v - a[k])
      const edge = LAYOUT.radius / Math.hypot(...along)
      const from = add(a, along.map((v) => v * edge))
      const to = add(b, along.map((v) => -v * edge))
      line(from, to, 0.9, TEAL, frame.link.strength, 2)
    }
    for (const { qubit, points, look } of frame.marks)
      for (let i = 1; i < points.length; i++) {
        const [a, b] = [points[i - 1], points[i]].map((p) => add(centres[qubit], fromBloch(p)))
        if (look === 'axis') line(a, b, 0.09, WHITE, 0.6, 0)
        else line(a, b, 0.34, TEAL, 1, 2)
      }

    gl.bindVertexArray(noArray)
    gl.enable(gl.BLEND)
    balls.use()
    gl.uniform3fv(balls.at('right'), camera.right)
    gl.uniform3fv(balls.at('up'), camera.up)
    gl.uniform4fv(balls.at('glow'), frame.glow)
    const list = [...centres.map((c) => [...c, LAYOUT.radius]), ...tips.map((t) => [...t, 0.7])]
    gl.uniform4fv(balls.at('balls'), list.flat())
    lines.use()
    gl.uniform4fv(lines.at('ends'), ends)
    gl.uniform4fv(lines.at('tints'), tints)
    gl.uniform2fv(lines.at('focal'), camera.focal)
    gl.uniform1f(lines.at('seconds'), frame.seconds)
    gl.depthMask(false)
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, tints.length / 4)
    balls.use()
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, list.length) // glass first, so the tips stay bright
    gl.depthMask(true)
    gl.disable(gl.BLEND)

    return centres.map((c) => {
      const [x, y, , w] = [0, 1, 2, 3].map((row) =>
        [...c, 1].reduce((sum, v, k) => sum + camera.matrix[4 * k + row] * v, 0),
      )
      return {
        x: ((x / w + shift[0] + 1) / 2) * canvas.clientWidth,
        y: ((1 - y / w - shift[1]) / 2) * canvas.clientHeight,
        radius: ((LAYOUT.radius * camera.focal[1]) / w / 2) * canvas.clientHeight,
      }
    })
  }

  const pick = (x: number, y: number) => {
    if (!last) return
    const { camera, shift } = last
    const across = ((2 * x) / canvas.clientWidth - 1 - shift[0]) / camera.focal[0]
    const upward = (1 - (2 * y) / canvas.clientHeight - shift[1]) / camera.focal[1]
    const ray = camera.out.map((v, k) => camera.right[k] * across + camera.up[k] * upward - v)
    if (ray[1] >= 0) return
    // sink through the layer of blocks until one is hit
    for (let up = LAYOUT.tall; up >= 0; up -= 0.1) {
      const t = (LAYOUT.image[1] + up - camera.eye[1]) / ray[1]
      const col = Math.floor(camera.eye[0] + ray[0] * t - LAYOUT.image[0] + 14)
      const row = Math.floor(camera.eye[2] + ray[2] * t - LAYOUT.image[2] + 14)
      const inside = col >= 0 && row >= 0 && col < SIDE && row < SIDE
      if (inside && up <= 0.3 + (LAYOUT.tall * levels[row * SIDE + col]) / 255) return (row >> 1) * 14 + (col >> 1)
    }
  }
  return { draw, pick, release: () => gl.getExtension('WEBGL_lose_context')?.loseContext() }
}
