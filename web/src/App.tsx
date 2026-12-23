import { Navigate, Route, Routes } from 'react-router'
import { AppShell } from './components/AppShell'
import { AboutPage } from './pages/about/AboutPage'
import { CircuitPage } from './pages/circuit/CircuitPage'
import { ClassifyPage } from './pages/classify/ClassifyPage'
import { HomePage } from './pages/home/HomePage'
import { PlaygroundPage } from './pages/playground/PlaygroundPage'
import { ResultsPage } from './pages/results/ResultsPage'

const PAGES = [
  { path: '/', label: 'Home', element: <HomePage /> },
  { path: '/circuit', label: 'Inside one filter', element: <CircuitPage /> },
  { path: '/playground', label: 'Playground', element: <PlaygroundPage /> },
  { path: '/classify', label: 'Classify', element: <ClassifyPage /> },
  { path: '/results', label: 'Results', element: <ResultsPage /> },
  { path: '/about', label: 'About', element: <AboutPage /> },
]

export default function App() {
  return (
    <AppShell pages={PAGES}>
      <Routes>
        {PAGES.map((p) => (
          <Route key={p.path} path={p.path} element={p.element} />
        ))}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  )
}
