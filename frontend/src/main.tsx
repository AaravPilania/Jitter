import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'

// Remove loader once React mounts
setTimeout(() => {
  const loader = document.getElementById('loader')
  if (loader) {
    loader.classList.add('loaded')
    setTimeout(() => loader.remove(), 500)
  }
}, 100)

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
