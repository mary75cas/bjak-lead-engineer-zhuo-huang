import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

// One .env at the repo root serves both back end and front end (envDir: "..").
// In dev, /api and /health are proxied to the FastAPI server so the browser needs no CORS.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, "..", "VITE_");
  const backend = env.VITE_BACKEND_URL || "http://127.0.0.1:8000";
  return {
    envDir: "..",
    plugins: [react()],
    // Pre-bundle React up front so the first page load never mixes two dependency builds (blank page).
    optimizeDeps: { include: ["react", "react-dom", "react-dom/client", "react/jsx-dev-runtime"] },
    server: {
      host: "127.0.0.1", // explicit IPv4 so http://localhost:5173 works on Windows too
      port: 5173,
      proxy: { "/api": backend, "/health": backend },
    },
  };
});
