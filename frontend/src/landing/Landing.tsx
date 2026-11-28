/**
 * The landing page: a plain product page in HTML and CSS.
 *
 * Every statement here is something the system does today. The example
 * result is a real measurement from the live service (Cubbon Park, Bengaluru,
 * Sentinel-2 scene of 8 December 2024), not an illustration.
 */

const CAPABILITIES = [
  {
    title: "Vegetation",
    text: "Measure how green an area is with the vegetation index (NDVI) from Sentinel-2.",
  },
  {
    title: "Water",
    text: "Check the water signal of lakes, coasts and rivers with the water index (NDWI).",
  },
  {
    title: "Built-up area",
    text: "See how built-up a neighbourhood looks with the built-up index (NDBI).",
  },
  {
    title: "Radar",
    text: "Read Sentinel-1 radar backscatter, which works through clouds and at night.",
  },
  {
    title: "Change between two dates",
    text: "Compare water, vegetation or built-up area for the same place in two periods.",
  },
  {
    title: "Whole cities",
    text: "Analyse areas up to about 45 km across at full 10 m resolution.",
  },
];

const STEPS = [
  {
    title: "Ask",
    text: "Type a question with a place and a month, the way you would say it.",
  },
  {
    title: "Find",
    text: "SatQuery locates the place and picks a suitable Sentinel image for that time.",
  },
  {
    title: "Check",
    text: "Clouds and bad pixels are masked, and the image values are checked before use.",
  },
  {
    title: "Measure",
    text: "The index is computed from the image itself, and every number is traced back to it.",
  },
];

const TRUST = [
  {
    title: "No AI key needed",
    text: "Questions are read on the server by rules and a small model we trained. Nothing is sent to an outside AI service.",
  },
  {
    title: "Numbers come from pixels",
    text: "Every value in an answer is checked against the measurement it came from before it is shown.",
  },
  {
    title: "Honest when it can't",
    text: "If a place, date or analysis is missing or unsupported, SatQuery asks or says so instead of guessing.",
  },
];

function Logo() {
  return (
    <a className="lp-logo" href="/" aria-label="SatQuery home">
      <span className="lp-logo-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" strokeWidth="1.8">
          <circle cx="12" cy="12" r="3.2" />
          <ellipse cx="12" cy="12" rx="10" ry="4.6" transform="rotate(-28 12 12)" />
        </svg>
      </span>
      <span>SatQuery</span>
    </a>
  );
}

function ExampleResult() {
  return (
    <figure className="lp-example" aria-label="Example result">
      <div className="lp-example-q">
        Show vegetation around Cubbon Park, Bengaluru in December 2024.
      </div>
      <div className="lp-example-body">
        <div className="lp-example-label">Vegetation index (NDVI)</div>
        <div className="lp-example-value">+0.5204</div>
        <p className="lp-example-text">
          The selected area shows a positive vegetation signal.
        </p>
        <dl className="lp-example-facts">
          <div>
            <dt>Image date</dt>
            <dd>8 December 2024</dd>
          </div>
          <div>
            <dt>Satellite</dt>
            <dd>Sentinel-2</dd>
          </div>
          <div>
            <dt>Usable pixels</dt>
            <dd>16,988 (99.5%)</dd>
          </div>
        </dl>
      </div>
      <figcaption>A real result from the live service.</figcaption>
    </figure>
  );
}

export function Landing() {
  return (
    <div className="lp">
      <header className="lp-header">
        <div className="lp-container lp-header-inner">
          <Logo />
          <nav className="lp-nav" aria-label="Main">
            <a href="#features">Features</a>
            <a href="#how">How it works</a>
            <a href="#data">Data</a>
          </nav>
          <a className="lp-btn lp-btn-primary lp-btn-sm" href="/app">
            Try SatQuery
          </a>
        </div>
      </header>

      <main>
        <section className="lp-hero">
          <div className="lp-container lp-hero-inner">
            <div className="lp-hero-copy">
              <h1>Satellite analysis in plain English</h1>
              <p className="lp-lead">
                Ask about vegetation, water, built-up area or radar for any
                place and month. SatQuery finds a Sentinel image, measures it,
                and shows you where every number came from.
              </p>
              <div className="lp-actions">
                <a className="lp-btn lp-btn-primary" href="/app">
                  Try SatQuery
                </a>
                <a className="lp-btn lp-btn-secondary" href="#how">
                  How it works
                </a>
              </div>
              <p className="lp-note">Free to use. No sign-in and no API key.</p>
            </div>
            <ExampleResult />
          </div>
        </section>

        <section id="features" className="lp-section">
          <div className="lp-container">
            <h2>What you can measure</h2>
            <p className="lp-section-lead">
              Six kinds of analysis on real Sentinel-1 and Sentinel-2 data.
            </p>
            <div className="lp-grid lp-grid-3">
              {CAPABILITIES.map((item) => (
                <div key={item.title} className="lp-card">
                  <h3>{item.title}</h3>
                  <p>{item.text}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section id="how" className="lp-section lp-section-alt">
          <div className="lp-container">
            <h2>How it works</h2>
            <p className="lp-section-lead">
              One question, four steps, usually in under a minute.
            </p>
            <ol className="lp-steps">
              {STEPS.map((step, index) => (
                <li key={step.title}>
                  <span className="lp-step-num">{index + 1}</span>
                  <h3>{step.title}</h3>
                  <p>{step.text}</p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section className="lp-section">
          <div className="lp-container">
            <h2>Built to be checked</h2>
            <div className="lp-grid lp-grid-3">
              {TRUST.map((item) => (
                <div key={item.title} className="lp-card lp-card-plain">
                  <h3>{item.title}</h3>
                  <p>{item.text}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section id="data" className="lp-section lp-section-alt">
          <div className="lp-container">
            <h2>Data sources</h2>
            <ul className="lp-data">
              <li>
                <strong>Sentinel-2 L2A</strong>
                <span>Optical images at 10 m, from Earth Search</span>
              </li>
              <li>
                <strong>Sentinel-1 RTC</strong>
                <span>Radar images, from Microsoft Planetary Computer</span>
              </li>
              <li>
                <strong>OpenStreetMap</strong>
                <span>Place names and the base map</span>
              </li>
            </ul>
            <p className="lp-small">
              SatQuery reports index values and radar measurements. It does
              not classify land cover, detect objects or confirm floods.
            </p>
          </div>
        </section>

        <section className="lp-cta">
          <div className="lp-container lp-cta-inner">
            <h2>Try it with your own question</h2>
            <a className="lp-btn lp-btn-primary" href="/app">
              Try SatQuery
            </a>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-container lp-footer-inner">
          <span>SatQuery · Smart India Hackathon 2026</span>
          <a href="/app">Workspace</a>
        </div>
      </footer>
    </div>
  );
}
