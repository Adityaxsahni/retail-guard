import type { NextConfig } from "next";

// Static export: `npm run build` writes plain HTML/JS/CSS to out/. Any static host can serve
// it, and so can the Retail Guard FastAPI server (it already serves web/out at /). The staff
// app talks to the API from the browser, at the address chosen on the sign-in page.
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  poweredByHeader: false,
  images: { unoptimized: true },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
