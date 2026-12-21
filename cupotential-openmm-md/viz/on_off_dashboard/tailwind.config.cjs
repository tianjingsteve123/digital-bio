/** Tailwind theme: every colour is a CSS variable from src/index.css, so light and dark swap in one place. */
module.exports = {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Archivo Variable"', '"Microsoft YaHei UI"', '"PingFang SC"', '"Noto Sans CJK SC"', "system-ui", "sans-serif"],
        mono: ['"Chivo Mono Variable"', "ui-monospace", '"Cascadia Mono"', "Consolas", "monospace"],
      },
      colors: {
        // shadcn/ui roles (HSL triples in index.css)
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        muted: { DEFAULT: "hsl(var(--muted))", foreground: "hsl(var(--muted-foreground))" },
        accent: { DEFAULT: "hsl(var(--accent))", foreground: "hsl(var(--accent-foreground))" },
        popover: { DEFAULT: "hsl(var(--popover))", foreground: "hsl(var(--popover-foreground))" },
        // dashboard roles (plain colours in index.css)
        page: "var(--page)",
        surface: { DEFAULT: "var(--surface)", 2: "var(--surface-2)" },
        ink: { DEFAULT: "var(--ink)", 2: "var(--ink-2)", 3: "var(--ink-3)" },
        rule: "var(--rule)",
        grid: "var(--grid)",
        axis: "var(--axis)",
        off: { DEFAULT: "var(--off)", soft: "var(--off-soft)" },
        on: { DEFAULT: "var(--on)", soft: "var(--on-soft)" },
        good: "var(--good)",
        warn: "var(--warn)",
        crit: "var(--crit)",
      },
      borderRadius: { lg: "var(--radius)", md: "calc(var(--radius) - 1px)", sm: "1px" },
    },
  },
  plugins: [require("tailwindcss-animate")],
};
