import { useEffect, useState } from 'react'

export type Dataset = 'mnist' | 'fashion'
export interface Sample {
  label: string
  /** 28 x 28 brightness values in [0, 1], row by row. */
  image: Float32Array
}
export type Samples = Record<Dataset, Sample[]>

export function decodePixels(base64: string): Float32Array {
  return Float32Array.from(atob(base64), (ch) => ch.charCodeAt(0) / 255)
}

/** The bundled test images, or the state of loading them. */
export function useSamples(): { samples?: Samples; failed: boolean } {
  const [samples, setSamples] = useState<Samples>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
      const response = await fetch(`${import.meta.env.BASE_URL}samples/samples.json`, { signal: abort.signal })
      if (!response.ok) throw new Error(`samples: ${response.status}`)
      const raw = (await response.json()) as Record<Dataset, { label: string; pixels: string }[]>
      const decode = (list: { label: string; pixels: string }[]) =>
        list.map((s) => ({ label: s.label, image: decodePixels(s.pixels) }))
      setSamples({ mnist: decode(raw.mnist), fashion: decode(raw.fashion) })
    }
    load().catch(() => {
      if (!abort.signal.aborted) setFailed(true)
    })
    return () => abort.abort()
  }, [])
  return { samples, failed }
}
