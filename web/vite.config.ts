import { copyFileSync } from 'node:fs'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'

/** GitHub Pages serves 404.html for unknown paths, so deep links such as /circuit still load the app. */
const pagesFallback = (): Plugin => ({
  name: 'pages-fallback',
  apply: 'build',
  closeBundle() {
    copyFileSync('dist/index.html', 'dist/404.html')
  },
})

// https://vite.dev/config/
export default defineConfig({
  base: '/quanvolution-lab/',
  // keep light-dark() as written: the fallback for older browsers cannot switch the black intro to night colours
  build: { cssTarget: ['chrome123', 'edge123', 'firefox120', 'safari17.5'] },
  server: { fs: { allow: ['.', '../results'] } }, // the results live next to web/, in results/
  plugins: [react(), pagesFallback()],
})
