/** @type {import('tailwindcss').Config} */
const c = (v) => `hsl(var(--${v}) / <alpha-value>)`;
module.exports = {
  content: [__dirname + "/index.html", __dirname + "/src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Fira Sans"', '"Segoe UI"', "system-ui", "sans-serif"],
        mono: ['"Fira Code"', "Consolas", "monospace"],
      },
      colors: {
        border: c("border"), input: c("border"), ring: c("primary"),
        background: c("background"), foreground: c("foreground"),
        primary: { DEFAULT: c("primary"), foreground: c("primary-foreground") },
        muted: { DEFAULT: c("muted"), foreground: c("muted-foreground") },
        accent: { DEFAULT: c("accent"), foreground: c("accent-foreground") },
        success: c("success"), warning: c("warning"),
        destructive: { DEFAULT: c("destructive"), foreground: c("primary-foreground") },
        card: c("card"), sidebar: c("sidebar"),
      },
      borderRadius: { lg: "10px", md: "8px", sm: "6px" },
    },
  },
  plugins: [require("tailwindcss-animate")],
};
