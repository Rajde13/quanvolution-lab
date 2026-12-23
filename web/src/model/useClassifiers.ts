import { useEffect, useState } from 'react'
import { buildClassifier, type Classifier, type ManifestEntry } from './classifier'
import type { Dataset } from './samples'

/** The five trained models for a dataset, about 1 MB, or the state of loading them. */
export function useClassifiers(dataset: Dataset): { classifiers?: Classifier[]; failed: boolean } {
  const [loaded, setLoaded] = useState<Partial<Record<Dataset, Classifier[] | 'failed'>>>({})
  const missing = !loaded[dataset]
  useEffect(() => {
    if (!missing) return
    const abort = new AbortController()
    const get = async (file: string) => {
      const response = await fetch(`${import.meta.env.BASE_URL}models/${file}`, { signal: abort.signal })
      if (!response.ok) throw new Error(`${file}: ${response.status}`)
      return response
    }
    const load = async () => {
      const { models } = (await (await get('manifest.json')).json()) as { models: ManifestEntry[] }
      return Promise.all(
        models
          .filter((m) => m.dataset === dataset)
          .map(async (m) => buildClassifier(m, await (await get(m.file)).arrayBuffer())),
      )
    }
    load()
      .catch(() => 'failed' as const)
      .then((result) => {
        if (!abort.signal.aborted) setLoaded((all) => ({ ...all, [dataset]: result }))
      })
    return () => abort.abort()
  }, [dataset, missing])
  const result = loaded[dataset]
  return result === 'failed' ? { failed: true } : { classifiers: result, failed: false }
}
