import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// During development the React app runs on :5173 and sends /api/* to FastAPI on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // MINIRAG_API lets a second copy of the app talk to another API port.
    proxy: { "/api": { target: process.env.MINIRAG_API ?? "http://localhost:8000", changeOrigin: true } },
  },
});
