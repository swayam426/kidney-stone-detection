import { useState } from "react";

const API = "/api"; // dev proxy -> http://localhost:8000

function gradeColor(grade) {
  return { Low: "#2e7d32", Moderate: "#f9a825", High: "#c62828", None: "#546e7a" }[grade] || "#546e7a";
}

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [forceSeg, setForceSeg] = useState(false);

  function onSelect(e) {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }

  async function analyze() {
    if (!file) return;
    setLoading(true); setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("force_segment", forceSeg);
      const res = await fetch(`${API}/analyze`, { method: "POST", body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      setResult(data);
    } catch (e) {
      setError(e.message || "Analysis failed. Is the API running on :8000?");
    } finally {
      setLoading(false);
    }
  }

  async function downloadReport() {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("case_id", (file.name || "case").replace(/\.[^.]+$/, ""));
    fd.append("force_segment", forceSeg);
    const res = await fetch(`${API}/report`, { method: "POST", body: fd });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "deepstone_report.pdf"; a.click();
    URL.revokeObjectURL(url);
  }

  const cls = result?.classification;
  const ksci = result?.ksci;
  const meas = result?.measurements;

  return (
    <div className="wrap">
      <header>
        <h1>DeepStone</h1>
        <p className="sub">AI-based kidney stone detection & quantitative assessment</p>
      </header>

      <section className="card upload">
        <input type="file" accept="image/*,.tif,.tiff" onChange={onSelect} />
        <label className="chk">
          <input type="checkbox" checked={forceSeg} onChange={(e) => setForceSeg(e.target.checked)} />
          Force segmentation (skip stone/non-stone gate)
        </label>
        <div className="actions">
          <button disabled={!file || loading} onClick={analyze}>
            {loading ? "Analysing…" : "Analyze"}
          </button>
          <button className="secondary" disabled={!result} onClick={downloadReport}>
            Download PDF report
          </button>
        </div>
        {error && <p className="error">{error}</p>}
      </section>

      {(preview || result) && (
        <section className="grid">
          <div className="card">
            <h3>Input CT</h3>
            {preview && <img src={result?.ct_image || preview} alt="CT" />}
          </div>
          <div className="card">
            <h3>Stone overlay</h3>
            {result?.overlay_image
              ? <img src={result.overlay_image} alt="overlay" />
              : <p className="muted">Run analysis (available when a stone is detected).</p>}
          </div>
        </section>
      )}

      {result && (
        <section className="grid">
          <div className="card">
            <h3>Classification</h3>
            <p className="big">{(cls?.label || "unknown").replace("_", " ")}</p>
            {cls?.probabilities && (
              <ul className="plain">
                {Object.entries(cls.probabilities).map(([k, v]) => (
                  <li key={k}><span>{k.replace("_", " ")}</span><b>{(v * 100).toFixed(1)}%</b></li>
                ))}
              </ul>
            )}
            {cls && !cls.available && <p className="muted">Classifier not trained yet.</p>}
          </div>

          <div className="card">
            <h3>KSCI — Complexity Index</h3>
            <div className="gauge" style={{ borderColor: gradeColor(ksci?.grade) }}>
              <span className="score" style={{ color: gradeColor(ksci?.grade) }}>
                {ksci?.score ?? 0}
              </span>
              <span className="denom">/ 100</span>
            </div>
            <p className="grade" style={{ background: gradeColor(ksci?.grade) }}>
              {ksci?.grade || "None"}
            </p>
            {ksci && ksci.size_component != null && (
              <ul className="plain small">
                <li><span>Size</span><b>{ksci.size_component}</b></li>
                <li><span>Area</span><b>{ksci.area_component}</b></li>
                <li><span>Count</span><b>{ksci.count_component}</b></li>
                <li><span>Location</span><b>{ksci.location_component}</b></li>
                <li><span>Shape</span><b>{ksci.shape_component}</b></li>
              </ul>
            )}
          </div>
        </section>
      )}

      {meas && meas.stone_count > 0 && (
        <section className="card">
          <h3>Measurements</h3>
          <div className="metrics">
            <Metric label="Stones" value={meas.stone_count} />
            <Metric label="Largest ⌀" value={`${meas.largest_diameter_mm} mm`} />
            <Metric label="Total area" value={`${meas.total_area_mm2} mm²`} />
            <Metric label="Est. volume" value={`${meas.total_volume_mm3} mm³`} />
          </div>
          <table>
            <thead><tr><th>#</th><th>Diam (mm)</th><th>Area (mm²)</th><th>Zone</th><th>Circularity</th></tr></thead>
            <tbody>
              {meas.stones.slice(0, 10).map((s) => (
                <tr key={s.id}>
                  <td>{s.id}</td><td>{s.max_diameter_mm}</td><td>{s.area_mm2}</td>
                  <td>{s.zone}</td><td>{s.circularity}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      <footer>
        Research & educational tool. Not a validated clinical device.
      </footer>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <span className="mlabel">{label}</span>
      <span className="mvalue">{value}</span>
    </div>
  );
}
