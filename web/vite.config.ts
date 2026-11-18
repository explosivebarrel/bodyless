import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// build output served by the FastAPI backend (server/app.py mounts /assets
// and serves index.html at /)
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
  server: {
    // dev proxy: npm run dev with the python server running on 8100
    proxy: {
      "/api": "http://127.0.0.1:8100",
      "/video.mjpeg": "http://127.0.0.1:8100",
      // ws:true or npm run dev gets no live status (WebSocket hits Vite)
      "/ws/status": { target: "http://127.0.0.1:8100", ws: true },
    },
  },
});
