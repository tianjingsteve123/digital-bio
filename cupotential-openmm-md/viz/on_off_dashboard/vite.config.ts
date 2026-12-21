import path from "path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

/** Strip Parcel's "data-url:" prefix from src/fonts.css so the dev server resolves the font files. */
function stripParcelDataUrl(): Plugin {
  return {
    name: "strip-parcel-data-url",
    enforce: "pre",
    transform(code, id) {
      return id.endsWith("fonts.css") ? code.replaceAll("data-url:", "") : null;
    },
  };
}

// Development server only (`pnpm dev`). The deliverable, bundle.html, is built by build.sh with Parcel.
export default defineConfig({
  plugins: [stripParcelDataUrl(), react()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
});
