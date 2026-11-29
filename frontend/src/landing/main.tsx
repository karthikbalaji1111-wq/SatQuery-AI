/**
 * Separate entry point for the landing page.
 *
 * A distinct Vite entry rather than a route inside the app, so the landing
 * page and the workspace keep separate bundles and stylesheets. The landing is the front door at `/`; "Try
 * SatQuery" is a plain link to `/app`, which is the real application.
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { Landing } from "./Landing";
import "./landing.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Landing />
  </StrictMode>,
);
