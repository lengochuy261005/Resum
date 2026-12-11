// CV Hub front end (served by app/server.py). Build: npm run build:hub -> ../../app/web
import path from "path";
import react from "@vitejs/plugin-react";
import autoprefixer from "autoprefixer";
import tailwindcss from "tailwindcss";
import { defineConfig } from "vite";

const here = import.meta.dirname;
export default defineConfig({
  root: here,
  base: "/static/",
  plugins: [react()],
  css: { postcss: { plugins: [tailwindcss({ config: path.join(here, "tailwind.config.cjs") }), autoprefixer()] } },
  resolve: { alias: { "@": path.join(here, "src") } },
  build: { outDir: path.resolve(here, "../../app/web"), emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
