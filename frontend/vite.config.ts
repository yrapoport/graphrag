import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The production build goes into the Python package, so `python -m graphrag_demo`
// serves the UI and the API from one process. In development, `npm run dev`
// proxies API calls to the FastAPI server on port 8000.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../graphrag_demo/static",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500,
  },
  server: {
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
