/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'bg-dark': '#0a0a0a',
        'surface': '#141414',
        'surface-elevated': '#1a1a1a',
        'accent-primary': '#00ff88',
        'accent-warning': '#ffed29',
        'accent-critical': '#ff3366',
        'accent-info': '#00d4ff',
        'text-primary': '#f5f5f5',
        'text-secondary': '#a0a0a0',
        'text-tertiary': '#6b6b6b',
      },
      fontFamily: {
        'sans': ['Inter Variable', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'system-ui', 'sans-serif'],
        'mono': ['IBM Plex Mono', 'SF Mono', 'Consolas', 'Courier New', 'monospace'],
      },
      fontSize: {
        'xs': 'clamp(0.75rem, 0.7rem + 0.2vw, 0.8rem)',
        'sm': 'clamp(0.875rem, 0.85rem + 0.15vw, 0.95rem)',
        'base': 'clamp(1rem, 0.95rem + 0.25vw, 1.125rem)',
        'lg': 'clamp(1.125rem, 1.05rem + 0.35vw, 1.35rem)',
        'xl': 'clamp(1.5rem, 1.3rem + 0.8vw, 2rem)',
        '2xl': 'clamp(2rem, 1.5rem + 2vw, 3rem)',
        '3xl': 'clamp(2.5rem, 2rem + 2.5vw, 4rem)',
      },
      spacing: {
        '1': 'clamp(0.25rem, 0.2rem + 0.2vw, 0.375rem)',
        '2': 'clamp(0.5rem, 0.45rem + 0.25vw, 0.75rem)',
        '3': 'clamp(0.75rem, 0.7rem + 0.3vw, 1rem)',
        '4': 'clamp(1rem, 0.9rem + 0.5vw, 1.5rem)',
        '6': 'clamp(1.5rem, 1.3rem + 1vw, 2.5rem)',
        '8': 'clamp(2rem, 1.75rem + 1.25vw, 3rem)',
        '12': 'clamp(3rem, 2.5rem + 2.5vw, 5rem)',
        '16': 'clamp(4rem, 3.5rem + 2.5vw, 6rem)',
      },
      borderRadius: {
        'DEFAULT': '12px',
      },
      transitionTimingFunction: {
        'smooth-enter': 'cubic-bezier(0.16, 1, 0.3, 1)',
        'bouncy': 'cubic-bezier(0.34, 1.56, 0.48, 1.19)',
        'expo-out': 'cubic-bezier(0.19, 1, 0.22, 1)',
      },
      transitionDuration: {
        'instant': '100ms',
        'fast': '200ms',
        'normal': '350ms',
        'slow': '500ms',
        'slower': '800ms',
        'slowest': '1200ms',
      },
      keyframes: {
        fadeInUp: {
          'from': { opacity: '0', transform: 'translate3d(0, 20px, 0)' },
          'to': { opacity: '1', transform: 'translate3d(0, 0, 0)' },
        },
        scaleInY: {
          'from': { transform: 'scale3d(1, 0, 1)', opacity: '0' },
          'to': { transform: 'scale3d(1, 1, 1)', opacity: '1' },
        },
        shimmer: {
          '0%': { transform: 'translate3d(-100%, 0, 0)' },
          '100%': { transform: 'translate3d(100%, 0, 0)' },
        },
        spin: {
          'to': { transform: 'rotate(360deg)' },
        },
      },
      animation: {
        'fade-in-up': 'fadeInUp 500ms cubic-bezier(0.16, 1, 0.3, 1) forwards',
        'scale-in-y': 'scaleInY 800ms cubic-bezier(0.19, 1, 0.22, 1) forwards',
        'shimmer': 'shimmer 1500ms ease-in-out infinite',
        'spin': 'spin 1000ms linear infinite',
      },
    },
  },
  plugins: [],
}
