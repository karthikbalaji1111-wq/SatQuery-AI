import { useState } from "react";

import "./App.css";

import type { AiProvider, ImageryResponse, NdwiOverlay } from "./api/types";
import { BackendStatus } from "./components/BackendStatus";
import { ModelSelector } from "./components/ModelSelector";
import {
  AgentAnswerPanel,
  AgentEvidencePanel,
  AgentObservationPanel,
  AgentPipeline,
  AgentQueryCard,
} from "./features/agent/AgentPanel";
import { useAgentRun } from "./features/agent/agentRun";
import { downloadOfficialReport } from "./features/report/download";
import { reportable } from "./features/report/officialReport";
import { runContextFrom } from "./features/agent/derive";
import type { MapAoi } from "./features/map/footprint";
import {
  buildEvidenceReport,
  evidenceFilename,
} from "./features/agent/evidenceReport";
import { MapPanel } from "./features/map/MapPanel";
import { WorkspaceIntro } from "./features/workspace/WorkspaceIntro";
import { QueryPanel } from "./features/query/QueryPanel";
import type { ManualEvidence } from "./features/query/QueryPanel";

/** A satellite mark. Inline so the shell needs no icon dependency. */
function BrandGlyph() {
  return (
    <span className="brand-glyph" aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
        <circle cx="12" cy="12" r="3.2" />
        <ellipse cx="12" cy="12" rx="10" ry="4.6" transform="rotate(-28 12 12)" />
      </svg>
    </span>
  );
}

/**
 * The workspace: a sidebar with the question, the result, the evidence and an
 * advanced search form, beside a full-height map. The agent's state lives in
 * `useAgentRun` so every panel reads from one run.
 */
export function App() {
  // The most recent scene preview, held here only so the map can draw it.
  // Both panels produce one; this is the result travelling upward, never a
  // second execution path.
  const [imagery, setImagery] = useState<ImageryResponse | null>(null);
  // Held beside the RGB preview rather than replacing it: they come from
  // different requests and different grids, and the map positions each by its
  // own corners.
  const [ndwi, setNdwi] = useState<NdwiOverlay | null>(null);
  const [change, setChange] = useState<NdwiOverlay | null>(null);
  // The extent a run resolved, so the viewport can show where an analysis
  // happened even when it requested no raster preview.
  const [aoi, setAoi] = useState<MapAoi | null>(null);
  // What the manual configuration path established. Accumulated rather than
  // replaced: the scene arrives with the preview and the measurements arrive
  // with the analysis, and the evidence panel wants both.
  const [manualEpoch, setManualEpoch] = useState(0);
  const [manual, setManual] = useState<ManualEvidence | null>(null);
  // Which backend answers the next run's visual step. Held here and read only
  // when a request is made, so switching it leaves the scene, the evidence,
  // the map and the query exactly as they are.
  // Which backend and model answer the next run's visual step. Held here and
  // read only when a request is made, so switching leaves the scene, the
  // evidence, the map and the query exactly as they are.
  const [inference, setInference] = useState<{
    provider: string;
    model: string;
  } | null>(null);
  // What the server said its default is. Used ONLY to attribute a finished
  // run; the request body still omits an untouched default so the server
  // remains the authority on what that default is.
  const [inferenceDefaults, setInferenceDefaults] = useState<{
    provider: string;
    model: string;
  } | null>(null);

  // Whether a run has resolved anything to place. The map is always mounted
  // (map-first); this only decides whether the intro still sits over it.
  const hasGeography = Boolean(imagery || aoi || ndwi || change);

  function mergeManual(next: ManualEvidence | null) {
    setManual((current) =>
      next === null || current === null
        ? next
        : {
            scene: next.scene ?? current.scene,
            imagery: next.imagery ?? current.imagery,
            sar_backscatter: next.sar_backscatter ?? current.sar_backscatter,
            measurements: next.measurements.length
              ? next.measurements
              : current.measurements,
            // Provenance accumulates the same way the visible evidence does:
            // the intent and execution arrive with the run, the analysis with
            // its result, and the export needs all three. Listed explicitly
            // because this merge builds a new object - a field omitted here is
            // a field silently dropped from the record.
            intent: next.intent ?? current.intent,
            execution: next.execution ?? current.execution,
            analysis: next.analysis ?? current.analysis,
          },
    );
  }

  const run = useAgentRun({
    onStart: () => {
      setManual(null);
      // Unmount the manual request owner so late responses cannot repaint.
      setManualEpoch((epoch) => epoch + 1);
    },
    provider: (inference?.provider ?? null) as AiProvider | null,
    model: inference?.model ?? null,
    // What to ATTRIBUTE the result to when the request named nothing: the
    // deployment default the server itself reported. Never sent.
    defaultProvider: inferenceDefaults?.provider ?? null,
    defaultModel: inferenceDefaults?.model ?? null,
    onImagery: setImagery,
    onNdwi: setNdwi,
    onChange: setChange,
    onAoi: setAoi,
  });

  /**
   * A completed result is on screen - from EITHER workflow.
   *
   * Export and the answer panel were gated on `run.result`, the agent's own
   * outcome, so a successful manual analysis left the rail saying "Run an
   * analysis" with its export disabled while its measurements sat in the panel
   * beside it. The two workflows stay separate; what they share is that both
   * can finish, and the presentation of a finished result should not depend on
   * which one did.
   */
  const manualComplete = Boolean(
    manual &&
      (manual.measurements.length > 0 ||
        manual.scene !== null ||
        manual.sar_backscatter),
  );
  const hasCompletedResult = run.result !== null || manualComplete;

  /**
   * Hand the reader an auditable record of the run.
   *
   * Assembled entirely from state already on screen, so it asks the server for
   * nothing and cannot disagree with what was displayed. It carries the
   * unflattering parts too - a withheld answer, failed grounding checks, a
   * window whose imagery could not be retrieved - because a report that only
   * records successes is not an audit.
   */
  function exportEvidence() {
    // `run.asked`, never `run.question`: the box stays editable after a run,
    // and the report must describe the question that produced these
    // measurements. Falls back to the draft only when nothing has run yet,
    // where the two are necessarily the same.
    const report = buildEvidenceReport(
      run.result,
      manual,
      run.asked?.question ?? run.question,
    );
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = evidenceFilename(
      runContextFrom(run.result)?.location ?? null,
    );
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="app">
      <header className="app-header">
        <a className="brand" href="/" aria-label="SatQuery home">
          <BrandGlyph />
          <h1>SatQuery</h1>
        </a>
        <nav className="app-nav" aria-label="Main">
          <a href="/">Home</a>
          <a href="/app" aria-current="page">
            Workspace
          </a>
        </nav>
        <div className="header-spacer" />
        {/* Selection only - no key reaches the browser. It changes the
            inference backend for the next run and nothing else. */}
        <ModelSelector
          value={inference?.model ?? null}
          onChange={setInference}
          onDefaults={setInferenceDefaults}
        />
        <BackendStatus />
      </header>

      <main className="app-main">
        {/* Left: the question and everything it produced, in reading order. */}
        <div className="sidebar">
          <AgentQueryCard run={run} />
          <AgentPipeline run={run} />
          <AgentAnswerPanel
            result={run.displayed}
            asked={run.stale ? null : run.asked}
            manualComplete={manualComplete}
            busy={run.busy}
            stale={run.stale}
          />
          <AgentObservationPanel
            evidence={run.displayed?.evidence ?? null}
            result={run.displayed}
            busy={run.busy}
            stale={run.stale}
            onExport={hasCompletedResult ? exportEvidence : undefined}
            onReport={
              hasCompletedResult && reportable(run.result) && run.asked
                ? () => downloadOfficialReport(run.result!, run.asked!.question)
                : undefined
            }
          />
          <AgentEvidencePanel
            evidence={run.displayed?.evidence ?? null}
            manual={manual}
            bbox={aoi}
            busy={run.busy}
            stale={run.stale}
          />
          <aside className="advanced" aria-label="Advanced search">
            <QueryPanel
              key={manualEpoch}
              onStart={() => {
                run.clear();
                setManual(null);
              }}
              onImagery={setImagery}
              onNdwi={setNdwi}
              onChange={setChange}
              onAoi={setAoi}
              runContext={runContextFrom(run.result)}
              onEvidence={mergeManual}
            />
          </aside>
        </div>

        {/* Right: the map. It is always mounted; until a question resolves a
            place, a short intro sits over it - never in place of it. */}
        <div className="map-area" data-empty={!hasGeography && !run.busy}>
          <div className="imagery-cell">
            <MapPanel
              aoi={aoi}
              imagery={imagery}
              ndwi={ndwi}
              change={change}
              busy={run.busy}
              stale={run.stale}
            />
            {!hasGeography && <WorkspaceIntro
                busy={run.busy}
                step={run.progress.at(-1)?.message ?? null}
                overlay
              />}
          </div>
        </div>
      </main>
    </div>
  );
}
