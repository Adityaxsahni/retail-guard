import type { MetadataRoute } from "next";

export const dynamic = "force-static";

// Installable on a phone's home screen: opens straight into the staff app.
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Retail Guard staff app",
    short_name: "Retail Guard",
    description: "Live alerts, incident review, POS holds and camera health for your store.",
    start_url: "/app/live/",
    scope: "/",
    display: "standalone",
    orientation: "any",
    background_color: "#f6f1e7",
    theme_color: "#f6f1e7",
    icons: [
      { src: "/icon-192.png", sizes: "192x192", type: "image/png" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
    ],
  };
}
