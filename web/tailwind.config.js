/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#0B0D14",
        surface: "#151925",
        elevated: "#1D2233",
        border: "#2A3045",
        primary: "#9181FF",
        accent: "#42DFC5",
        ink: "#F2F1F8",
        muted: "#9BA3BF",
      },
      fontFamily: {
        sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
