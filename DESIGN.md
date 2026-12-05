# Jitter Dashboard Design System

**Quality bar**: Agency-level premium (Awwwards/Codrops calibre). Smooth, meaningful animations that enhance the data story, not generic admin templates.

## Color Palette

### Primary Colors
- **Background Dark**: `#0a0a0a` (deep void, not pure black for better contrast layers)
- **Surface**: `#141414` (cards, elevated elements)
- **Surface Elevated**: `#1a1a1a` (hover states, modals)

### Accent Colors
- **Primary Accent**: `#00ff88` (vibrant green for flaky indicators, success states)
- **Warning**: `#ffed29` (yellow for medium-risk tests, attention states)
- **Critical**: `#ff3366` (red for high-risk flaky tests)
- **Info**: `#00d4ff` (cyan for informational states)

### Text Colors
- **Text Primary**: `#f5f5f5` (off-white, easier on eyes than pure white)
- **Text Secondary**: `#a0a0a0` (muted gray for secondary content)
- **Text Tertiary**: `#6b6b6b` (subtle gray for metadata)

### Borders & Dividers
- **Border Subtle**: `rgba(255, 255, 255, 0.08)` (barely-there separators)
- **Border Default**: `rgba(255, 255, 255, 0.12)` (standard borders)
- **Border Emphasis**: `rgba(255, 255, 255, 0.24)` (highlighted borders)

## Typography

### Font Stacks

**Primary (UI)**: 
```css
font-family: 'Inter Variable', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
```

**Monospace (Code, Data)**:
```css
font-family: 'IBM Plex Mono', 'SF Mono', 'Consolas', 'Courier New', monospace;
```

**Display (Headlines)**:
```css
font-family: 'Inter Variable', -apple-system, BlinkMacSystemFont, sans-serif;
font-weight: 700;
letter-spacing: -0.04em;
```

### Type Scale (Fluid with clamp)

```css
--text-xs: clamp(0.75rem, 0.7rem + 0.2vw, 0.8rem);      /* 12-13px */
--text-sm: clamp(0.875rem, 0.85rem + 0.15vw, 0.95rem);  /* 14-15px */
--text-base: clamp(1rem, 0.95rem + 0.25vw, 1.125rem);   /* 16-18px */
--text-lg: clamp(1.125rem, 1.05rem + 0.35vw, 1.35rem);  /* 18-21px */
--text-xl: clamp(1.5rem, 1.3rem + 0.8vw, 2rem);         /* 24-32px */
--text-2xl: clamp(2rem, 1.5rem + 2vw, 3rem);            /* 32-48px */
--text-3xl: clamp(2.5rem, 2rem + 2.5vw, 4rem);          /* 40-64px */
```

### Line Heights
- **Tight**: 1.15 (headlines)
- **Normal**: 1.5 (body text)
- **Relaxed**: 1.65 (long-form reading)

## Spacing System

Consistent 8px base unit with fluid scaling:

```css
--space-1: clamp(0.25rem, 0.2rem + 0.2vw, 0.375rem);   /* 4-6px */
--space-2: clamp(0.5rem, 0.45rem + 0.25vw, 0.75rem);   /* 8-12px */
--space-3: clamp(0.75rem, 0.7rem + 0.3vw, 1rem);       /* 12-16px */
--space-4: clamp(1rem, 0.9rem + 0.5vw, 1.5rem);        /* 16-24px */
--space-6: clamp(1.5rem, 1.3rem + 1vw, 2.5rem);        /* 24-40px */
--space-8: clamp(2rem, 1.75rem + 1.25vw, 3rem);        /* 32-48px */
--space-12: clamp(3rem, 2.5rem + 2.5vw, 5rem);         /* 48-80px */
--space-16: clamp(4rem, 3.5rem + 2.5vw, 6rem);         /* 64-96px */
```

## Motion & Animation

### Easing Functions

**Standard Ease Out** (most transitions):
```css
cubic-bezier(0.25, 0.46, 0.45, 0.94)
```

**Bouncy** (playful micro-interactions):
```css
cubic-bezier(0.34, 1.56, 0.48, 1.19)
```

**Smooth Enter** (page/section transitions):
```css
cubic-bezier(0.16, 1, 0.3, 1)
```

**Sharp Exit** (dismissals, closures):
```css
cubic-bezier(0.4, 0, 0.6, 1)
```

**Expo Out** (dramatic reveals):
```css
cubic-bezier(0.19, 1, 0.22, 1)
```

### Duration Scale

```css
--duration-instant: 100ms;   /* Immediate feedback */
--duration-fast: 200ms;      /* Quick interactions */
--duration-normal: 350ms;    /* Standard transitions */
--duration-slow: 500ms;      /* Deliberate animations */
--duration-slower: 800ms;    /* Page transitions */
--duration-slowest: 1200ms;  /* Hero animations */
```

### Animation Principles

1. **Meaningful Motion**: Every animation tells a story or provides feedback
2. **Performance First**: Only animate `transform` and `opacity` (composite properties)
3. **Hardware Acceleration**: Use `translate3d()`, `scale3d()`, `rotate3d()` to trigger GPU
4. **Avoid Layout Thrashing**: Never animate `width`, `height`, `top`, `left`, `margin`, `padding`
5. **Will-Change Sparingly**: Only on elements actively animating, remove after
6. **Stagger Delays**: 50-80ms between list items, 100-150ms between sections

### Specific Animations

#### Staggered Reveals (Page Load)
```css
/* Container */
opacity: 0;
transform: translate3d(0, 20px, 0);
animation: fadeInUp var(--duration-slow) var(--ease-smooth-enter) forwards;

/* Children with stagger */
animation-delay: calc(var(--index) * 80ms + 150ms);

@keyframes fadeInUp {
  to {
    opacity: 1;
    transform: translate3d(0, 0, 0);
  }
}
```

#### Chart Entry Animation
```css
/* Bars/lines grow from 0 */
transform-origin: bottom center;
animation: scaleInY 800ms cubic-bezier(0.19, 1, 0.22, 1) forwards;

@keyframes scaleInY {
  from {
    transform: scale3d(1, 0, 1);
    opacity: 0;
  }
  to {
    transform: scale3d(1, 1, 1);
    opacity: 1;
  }
}
```

#### Hover State (Cards)
```css
.card {
  transition: transform var(--duration-normal) var(--ease-bouncy),
              box-shadow var(--duration-normal) ease,
              border-color var(--duration-fast) ease;
  will-change: transform;
}

.card:hover {
  transform: translate3d(0, -4px, 0) scale3d(1.01, 1.01, 1);
  box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5);
  border-color: rgba(255, 255, 255, 0.24);
}

.card:active {
  transform: translate3d(0, -2px, 0) scale3d(0.99, 0.99, 1);
  transition-duration: var(--duration-instant);
}
```

#### Button Interaction
```css
.button {
  position: relative;
  overflow: hidden;
  transition: transform var(--duration-fast) var(--ease-bouncy),
              background-color var(--duration-fast) ease;
}

.button::before {
  content: '';
  position: absolute;
  inset: 0;
  background: rgba(255, 255, 255, 0.1);
  transform: scale3d(0, 0, 1);
  transition: transform var(--duration-normal) var(--ease-bouncy);
  border-radius: inherit;
}

.button:hover::before {
  transform: scale3d(1, 1, 1);
}

.button:hover {
  transform: scale3d(1.05, 1.05, 1);
}

.button:active {
  transform: scale3d(0.95, 0.95, 1);
}
```

#### Spinner / Loading State
```css
@keyframes spin {
  to { transform: rotate(360deg); }
}

.spinner {
  animation: spin 1000ms linear infinite;
  will-change: transform;
}
```

#### Shimmer Effect (Loading Skeletons)
```css
@keyframes shimmer {
  0% { transform: translate3d(-100%, 0, 0); }
  100% { transform: translate3d(100%, 0, 0); }
}

.skeleton {
  position: relative;
  overflow: hidden;
  background: var(--surface);
}

.skeleton::after {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(
    90deg,
    transparent 0%,
    rgba(255, 255, 255, 0.08) 50%,
    transparent 100%
  );
  animation: shimmer 1500ms ease-in-out infinite;
  will-change: transform;
}
```

### Reduced Motion

**Always respect user preferences**:

```css
@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
```

## Component Patterns

### Cards

```css
.card {
  background: var(--surface);
  border: 1px solid var(--border-default);
  border-radius: 12px;
  padding: var(--space-6);
  transition: all var(--duration-normal) var(--ease-bouncy);
  will-change: transform;
}

.card:hover {
  transform: translate3d(0, -4px, 0);
  border-color: var(--border-emphasis);
  box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5);
}
```

### Test Risk Badge

```css
.risk-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  font-family: var(--font-mono);
  font-size: var(--text-xs);
  font-weight: 500;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  transition: transform var(--duration-fast) var(--ease-bouncy),
              box-shadow var(--duration-fast) ease;
}

.risk-badge--high {
  background: rgba(255, 51, 102, 0.15);
  color: #ff3366;
  border: 1px solid rgba(255, 51, 102, 0.3);
}

.risk-badge--medium {
  background: rgba(255, 237, 41, 0.15);
  color: #ffed29;
  border: 1px solid rgba(255, 237, 41, 0.3);
}

.risk-badge--low {
  background: rgba(0, 255, 136, 0.15);
  color: #00ff88;
  border: 1px solid rgba(0, 255, 136, 0.3);
}

.risk-badge:hover {
  transform: scale3d(1.05, 1.05, 1);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
}
```

### Chart Containers

```css
.chart-wrapper {
  position: relative;
  padding: var(--space-6);
  background: var(--surface);
  border: 1px solid var(--border-default);
  border-radius: 12px;
  overflow: hidden;
}

.chart-wrapper::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 1px;
  background: linear-gradient(
    90deg,
    transparent,
    rgba(255, 255, 255, 0.2) 50%,
    transparent
  );
  opacity: 0;
  animation: sweepLine 2s ease-in-out forwards;
  animation-delay: 300ms;
}

@keyframes sweepLine {
  0% {
    opacity: 0;
    transform: translate3d(-100%, 0, 0);
  }
  50% {
    opacity: 1;
  }
  100% {
    opacity: 0;
    transform: translate3d(100%, 0, 0);
  }
}
```

## Page Transitions

### Route Change
```typescript
// Exit current page
element.style.opacity = '0';
element.style.transform = 'translate3d(0, -20px, 0)';
await new Promise(resolve => setTimeout(resolve, 300));

// Enter new page
newElement.style.opacity = '0';
newElement.style.transform = 'translate3d(0, 20px, 0)';
requestAnimationFrame(() => {
  newElement.style.transition = 'all 500ms cubic-bezier(0.16, 1, 0.3, 1)';
  newElement.style.opacity = '1';
  newElement.style.transform = 'translate3d(0, 0, 0)';
});
```

## Performance Requirements

1. **60 FPS Minimum**: All animations must maintain 60fps (16.67ms per frame)
2. **Bundle Size**: 
   - Initial JS: < 150KB gzipped
   - Initial CSS: < 30KB gzipped
   - Lazy load chart libraries
3. **Code Splitting**: Route-based splitting, chart components lazy loaded
4. **Image Optimization**: WebP with PNG fallback, responsive images
5. **Lighthouse Targets**:
   - Performance: 90+
   - Accessibility: 100
   - Best Practices: 95+
   - SEO: 90+

## Accessibility

1. **Keyboard Navigation**: Full keyboard support, visible focus states
2. **Focus Indicators**: 
```css
*:focus-visible {
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
  border-radius: 4px;
}
```
3. **Screen Reader**: Proper ARIA labels, semantic HTML
4. **Color Contrast**: WCAG AA minimum (4.5:1 for text)
5. **Motion Sensitivity**: Respect `prefers-reduced-motion`

## Development Guidelines

1. **CSS-in-JS**: Use Tailwind CSS v4 + CSS variables for theming
2. **Animation Library**: Framer Motion for React (declarative, performant)
3. **Chart Library**: Recharts or Chart.js (tree-shakeable, modern)
4. **Icons**: Lucide React (consistent, optimized SVGs)
5. **State Management**: Zustand (lightweight, TypeScript-first)

## Micro-Interaction Examples

### Success Flash
```typescript
// When a test is successfully quarantined
element.animate([
  { background: 'rgba(0, 255, 136, 0.3)' },
  { background: 'rgba(0, 255, 136, 0)' }
], {
  duration: 800,
  easing: 'cubic-bezier(0.19, 1, 0.22, 1)'
});
```

### Data Update Pulse
```typescript
// When new test data arrives
element.animate([
  { transform: 'scale3d(1, 1, 1)', opacity: 1 },
  { transform: 'scale3d(1.05, 1.05, 1)', opacity: 0.9 },
  { transform: 'scale3d(1, 1, 1)', opacity: 1 }
], {
  duration: 400,
  easing: 'cubic-bezier(0.34, 1.56, 0.48, 1.19)'
});
```

### Tooltip Entrance
```css
.tooltip {
  transform: scale3d(0.9, 0.9, 1) translate3d(0, 10px, 0);
  opacity: 0;
  pointer-events: none;
  transition: all 200ms cubic-bezier(0.16, 1, 0.3, 1);
}

.tooltip.is-visible {
  transform: scale3d(1, 1, 1) translate3d(0, 0, 0);
  opacity: 1;
  pointer-events: auto;
}
```

---

**Remember**: Quality over quantity. Every animation should serve a purpose—guiding attention, providing feedback, or telling the data story. Smooth, meaningful motion that respects the user's time and attention.
