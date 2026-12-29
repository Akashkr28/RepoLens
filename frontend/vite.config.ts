import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // The browser only talks to this server, so the API needs no CORS rules.
      "/api": {
        target: process.env.REPOLENS_API_URL ?? "http://127.0.0.1:8010",
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
  test: { environment: "happy-dom" },
});
