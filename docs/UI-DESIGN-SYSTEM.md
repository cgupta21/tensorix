# TENSORIX UI Design System

| Token | Value | Usage |
| --- | --- | --- |
| Canvas | `#0B0D14` | Application background |
| Surface | `#151925` | Cards, sidebar, header |
| Elevated | `#1D2233` | Secondary buttons & hover states |
| Border | `#2A3045` | Subtle structural dividers |
| Primary | `#9181FF` | Primary actions, active nav, graph edges |
| Accent | `#42DFC5` | Status indicators, telemetry highlights, metrics |
| Text | `#F2F1F8` | High-contrast foreground text |
| Muted | `#9BA3BF` | Secondary labels and captions |

- **Typography:** IBM Plex Sans (UI) and JetBrains Mono (tensors, metrics, logs, IDs).
- **Signature Animation:** `.neural-pulse` status indicator with `@media (prefers-reduced-motion: reduce)` fallback disabling animation automatically.
- **Layout:** Responsive collapsible desktop sidebar (`w-60` ↔ `w-16`), mobile navigation drawer, and persistent engine/auth status bar.
