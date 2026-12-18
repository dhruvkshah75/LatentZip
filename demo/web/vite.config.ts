import { defineConfig } from "vite";

// Relative URLs, so the same build runs at / (demo/server.py) and at /LatentZip/ (GitHub Pages).
export default defineConfig({
  base: "./",
  build: { outDir: "../static", emptyOutDir: true },
  server: { proxy: { "^/(api|kodak|info.json|rd.json)": "http://localhost:7860" } },
});
