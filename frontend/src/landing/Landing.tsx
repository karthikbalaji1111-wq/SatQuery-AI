/**
 * The landing page, set like a short editorial feature.
 *
 * Everything on it is real: the image is a Sentinel-2 scene fetched through
 * SatQuery's own imagery endpoint, and every figure is a measurement the live
 * service returned. Nothing is illustrated or invented.
 */

const FIGURES = [
  {
    kicker: "Water index",
    value: "+0.1466",
    unit: "NDWI",
    caption: "Marina Beach, Chennai · 4 January 2025",
  },
  {
    kicker: "Vegetation index",
    value: "+0.5204",
    unit: "NDVI",
    caption: "Cubbon Park, Bengaluru · 8 December 2024",
  },
  {
    kicker: "Radar backscatter",
    value: "−5.44",
    unit: "dB, VV",
    caption: "Marina Beach, Chennai · 11 January 2025",
  },
];

const MEASURES = [
  {
    title: "Vegetation",
    text: "How green an area is, from the vegetation index (NDVI) of a Sentinel-2 image.",
  },
  {
    title: "Water",
    text: "The water signal of lakes, coasts and rivers, from the water index (NDWI).",
  },
  {
    title: "Built-up area",
    text: "How built-up a neighbourhood looks, from the built-up index (NDBI).",
  },
  {
    title: "Radar",
    text: "Sentinel-1 radar backscatter, which sees through cloud and works at night.",
  },
  {
    title: "Change between two dates",
    text: "Water, vegetation or built-up area for the same place in two periods.",
  },
  {
    title: "Whole cities",
    text: "Areas up to about 45 km across, read at the full 10 m resolution.",
  },
];

const STEPS = [
  {
    title: "You ask",
    text: "A question with a place and a month, written the way you would say it.",
  },
  {
    title: "It finds the image",
    text: "The place is located and the clearest Sentinel image for that time is chosen.",
  },
  {
    title: "It checks the pixels",
    text: "Cloud, shadow and missing data are masked; the values are verified before use.",
  },
  {
    title: "It measures and explains",
    text: "The answer is computed from the image, and every number is traced back to it.",
  },
];

function Wordmark() {
  return (
    <a className="lp-wordmark" href="/" aria-label="SatQuery home">
      SatQuery
    </a>
  );
}

export function Landing() {
  return (
    <div className="lp">
      <header className="lp-masthead">
        <div className="lp-wrap lp-masthead-inner">
          <Wordmark />
          <nav className="lp-nav" aria-label="Main">
            <a href="#measures">What it measures</a>
            <a href="#method">Method</a>
            <a href="#sources">Sources</a>
          </nav>
          <a className="lp-button lp-button-small" href="/app">
            Try SatQuery
          </a>
        </div>
      </header>

      <main>
        <section className="lp-hero">
          <img
            className="lp-hero-image"
            src="/landing/chennai-coast-sentinel2-2025-01-04.jpg"
            width={1360}
            height={1097}
            alt=""
          />
          <div className="lp-hero-shade" aria-hidden="true" />
          <div className="lp-wrap lp-hero-inner">
            <div className="lp-hero-text">
              <p className="lp-kicker lp-kicker-light">
                Satellite analysis in plain English
              </p>
              <h1>Ask the satellite. Get a measured answer.</h1>
              <p className="lp-standfirst">
                Ask about vegetation, water, built-up area or radar for any
                place and month. SatQuery finds the Sentinel image, measures it,
                and shows where every number came from.
              </p>
              <div className="lp-hero-actions">
                <a className="lp-button lp-button-light" href="/app">
                  Try SatQuery
                </a>
                <a className="lp-button lp-button-outline" href="#method">
                  How it works
                </a>
              </div>
              <p className="lp-meta">Free to use. No sign-in, no API key.</p>
            </div>
          </div>
          <p className="lp-hero-credit">
            Chennai coast, Sentinel-2, 4 January 2025. Contains modified
            Copernicus Sentinel data 2025.
          </p>
        </section>

        <section className="lp-figures" aria-label="Example measurements">
          <div className="lp-wrap lp-figures-grid">
            {FIGURES.map((figure) => (
              <div key={figure.kicker} className="lp-stat">
                <p className="lp-kicker">{figure.kicker}</p>
                <p className="lp-stat-value">
                  {figure.value}
                  <span className="lp-stat-unit">{figure.unit}</span>
                </p>
                <p className="lp-stat-caption">{figure.caption}</p>
              </div>
            ))}
          </div>
          <p className="lp-wrap lp-figures-note">
            Real results from the live service.
          </p>
        </section>

        <section id="measures" className="lp-section">
          <div className="lp-wrap lp-section-grid">
            <div className="lp-section-head">
              <p className="lp-kicker">Capabilities</p>
              <h2>What it measures</h2>
              <p className="lp-section-lead">
                Six analyses on real Sentinel-1 and Sentinel-2 data, for any
                place and month you name.
              </p>
            </div>
            <ol className="lp-list">
              {MEASURES.map((item, index) => (
                <li key={item.title}>
                  <span className="lp-list-num">
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  <div>
                    <h3>{item.title}</h3>
                    <p>{item.text}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section id="method" className="lp-section lp-section-tint">
          <div className="lp-wrap">
            <div className="lp-section-head lp-section-head-wide">
              <p className="lp-kicker">Method</p>
              <h2>How an answer is made</h2>
            </div>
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
          <div className="lp-wrap lp-principles">
            <blockquote className="lp-pull">
              Every number in an answer is checked against the measurement it
              came from before you see it.
            </blockquote>
            <div className="lp-principles-list">
              <div>
                <h3>No AI key needed</h3>
                <p>
                  Questions are read on the server by rules and a small model
                  trained for this. Nothing is sent to an outside AI service.
                </p>
              </div>
              <div>
                <h3>It says when it can't</h3>
                <p>
                  If a place, a date or the analysis is missing or not
                  supported, SatQuery asks or says so instead of guessing.
                </p>
              </div>
            </div>
          </div>
        </section>

        <section id="sources" className="lp-section lp-section-rule">
          <div className="lp-wrap lp-section-grid">
            <div className="lp-section-head">
              <p className="lp-kicker">Sources</p>
              <h2>Where the data comes from</h2>
            </div>
            <div>
              <dl className="lp-sources">
                <div>
                  <dt>Sentinel-2 L2A</dt>
                  <dd>Optical images at 10 m, via Earth Search.</dd>
                </div>
                <div>
                  <dt>Sentinel-1 RTC</dt>
                  <dd>Radar images, via Microsoft Planetary Computer.</dd>
                </div>
                <div>
                  <dt>OpenStreetMap</dt>
                  <dd>Place names and the base map.</dd>
                </div>
              </dl>
              <p className="lp-sources-note">
                SatQuery reports index values and radar measurements. It does
                not classify land cover, detect objects or confirm floods.
              </p>
            </div>
          </div>
        </section>

        <section className="lp-closing">
          <div className="lp-wrap lp-closing-inner">
            <h2>Ask your first question.</h2>
            <a className="lp-button" href="/app">
              Try SatQuery
            </a>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-wrap lp-footer-inner">
          <span className="lp-wordmark lp-wordmark-small">SatQuery</span>
          <span>Smart India Hackathon 2026</span>
          <a href="/app">Open the workspace</a>
        </div>
      </footer>
    </div>
  );
}
