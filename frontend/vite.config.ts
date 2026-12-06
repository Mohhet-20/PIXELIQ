/// <reference types="vitest/config" />
import { randomUUID } from "node:crypto";
import { fileURLToPath } from "node:url";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";

// During development the backend runs on port 8000; the dev server proxies the API so the browser talks to one
// origin (no CORS needed). Override the target with PIXELIQ_API_TARGET.
const apiTarget = process.env.PIXELIQ_API_TARGET ?? "http://127.0.0.1:8000";

const DEFAULT_MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
// The backend's allowance for the multipart envelope around the file (MULTIPART_OVERHEAD_BYTES in main.py).
const MULTIPART_OVERHEAD_BYTES = 64 * 1024;

/**
 * Refuse uploads whose declared size is over the limit before the dev proxy forwards them, as a production
 * reverse proxy does (for example nginx `client_max_body_size`). Without it, the backend answers 413 at once
 * and closes the connection while the proxy is still sending the body; the proxy then fails with
 * ECONNRESET and turns the 413 into a 502. Smaller bodies are forwarded and fully checked by the backend.
 * The oversized body is read and discarded (on the local machine, in development only) before the 413.
 */
function uploadLimitGuard(maxUploadBytes: number): Plugin {
  return {
    name: "pixeliq-upload-limit",
    configureServer(server) {
      server.middlewares.use("/api/v1/analyze", (req, res, next) => {
        const declared = Number(req.headers["content-length"]);
        if (req.method !== "POST" || !(declared > maxUploadBytes + MULTIPART_OVERHEAD_BYTES)) {
          next();
          return;
        }
        // Read the rest of the body before answering. Answering first and closing the connection while the
        // client is still sending makes the socket reset, and the client can lose the 413 (seen on Windows).
        req.on("error", () => res.destroy());
        req.on("end", () => {
          const requestId = randomUUID();
          res.writeHead(413, { "Content-Type": "application/json", "X-Request-ID": requestId });
          res.end(
            JSON.stringify({
              error: {
                code: "FILE_TOO_LARGE",
                message: "The upload exceeds the maximum allowed size.",
                details: { max_upload_bytes: maxUploadBytes },
                request_id: requestId,
              },
            }),
          );
        });
        req.resume();
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  // VITE_MAX_UPLOAD_BYTES (frontend/.env) must equal the backend's PIXELIQ_MAX_UPLOAD_BYTES.
  const configured = Number(
    loadEnv(mode, fileURLToPath(new URL(".", import.meta.url)), "VITE_").VITE_MAX_UPLOAD_BYTES,
  );
  const maxUploadBytes =
    Number.isFinite(configured) && configured > 0 ? configured : DEFAULT_MAX_UPLOAD_BYTES;
  return {
    plugins: [react(), tailwindcss(), uploadLimitGuard(maxUploadBytes)],
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": { target: apiTarget, changeOrigin: false },
        "/health": { target: apiTarget },
        "/ready": { target: apiTarget },
      },
    },
    test: {
      environment: "jsdom",
      globals: true,
      setupFiles: ["./src/test/setup.ts"],
      css: false,
      restoreMocks: true,
    },
  };
});
