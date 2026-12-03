import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tsconfigPaths from "vite-tsconfig-paths";

export default defineConfig({
  plugins: [tsconfigPaths(), react()],
  test: {
    // Server-side code by default; component tests opt into jsdom with a
    // "@vitest-environment jsdom" comment at the top of the file.
    environment: "node",
    include: ["src/**/*.test.{ts,tsx}"],
    server: {
      deps: {
        // next-auth imports "next/server" the way Next's bundler resolves it,
        // extension-less, which Node's own loader rejects.
        inline: ["next-auth"],
      },
    },
  },
});
