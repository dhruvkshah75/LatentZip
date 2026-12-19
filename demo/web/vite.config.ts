import { defineConfig } from "vite";

// Relative URLs, so the same build runs at / on Vercel and with demo/server.py, and in any folder of another host.
export default defineConfig({
  base: "./",
  build: { outDir: "../static", emptyOutDir: true, chunkSizeWarningLimit: 800 }, // three.js is most of the bundle
  server: { proxy: { "^/(api|kodak|info.json|rd.json)": "http://localhost:7860" } },
});
