import React, { useEffect, useState, useCallback } from "react";

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}

export default function App() {
  const [stats, setStats] = useState([]);
  const [scenario, setScenario] = useState("");
  const [queue, setQueue] = useState([]);
  const [error, setError] = useState(null);
  const [weights, setWeights] = useState(null);

  const loadStats = useCallback(
    () => api("/api/stats").then(setStats).catch((e) => setError(e.message)),
    []
  );
  useEffect(() => {
    loadStats();
  }, [loadStats]);
  useEffect(() => {
    if (!scenario && stats.length) setScenario(stats[0].scenario_id);
  }, [stats, scenario]);
  useEffect(() => {
    if (!scenario) return;
    api(`/api/queue/${encodeURIComponent(scenario)}?limit=50`)
      .then(setQueue)
      .catch((e) => setError(e.message));
  }, [scenario]);

  async function decide(row, accepted) {
    setQueue((q) => q.filter((r) => r.scene_token !== row.scene_token));
    try {
      await api("/api/labels", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_token: row.scene_token, scenario_id: scenario, accepted }),
      });
      loadStats();
    } catch (e) {
      setError(e.message);
    }
  }

  async function retrain() {
    setError(null);
    try {
      const res = await api(`/api/retrain/${encodeURIComponent(scenario)}`, { method: "POST" });
      setWeights(res);
      setQueue(await api(`/api/queue/${encodeURIComponent(scenario)}?limit=50`));
    } catch (e) {
      setError(e.message);
    }
  }

  const current = stats.find((s) => s.scenario_id === scenario);

  return (
    <main>
      <header>
        <h1>SceneMine triage</h1>
        <select value={scenario} onChange={(e) => setScenario(e.target.value)}>
          {stats.map((s) => (
            <option key={s.scenario_id} value={s.scenario_id}>
              {s.scenario_id}
            </option>
          ))}
        </select>
        {current && (
          <span className="stats">
            {current.candidates} candidates · {current.labeled} reviewed · {current.accepted ?? 0} accepted
          </span>
        )}
        <button onClick={retrain} disabled={!scenario}>
          Retrain ranker
        </button>
      </header>

      {error && <p className="error">{error}</p>}
      {weights && (
        <p className="weights">
          Trained on {weights.n_labels} labels. Weights:{" "}
          {Object.entries(weights.weights)
            .map(([k, v]) => `${k} ${v.toFixed(2)}`)
            .join(" · ")}
        </p>
      )}

      <ul className="queue">
        {queue.map((r) => (
          <li key={r.scene_token} className="card">
            <div className="meta">
              <strong>{r.scene_token}</strong> · drive {r.drive_id} · rank {r.rank_score.toFixed(2)}
            </div>
            <div className="facts">
              samples {r.n_samples} · actor types {r.n_actor_types} · ego{" "}
              {Number(r.ego_speed_mps ?? 0).toFixed(1)} m/s · yaw {Number(r.ego_yaw_rate ?? 0).toFixed(2)}
              {r.clip_score != null && <> · CLIP {Number(r.clip_score).toFixed(3)}</>}
            </div>
            {r.vlm_reason && (
              <div className="vlm">
                VLM: {r.vlm_match ? "match" : "no match"} — {r.vlm_reason}
              </div>
            )}
            <div className="actions">
              <button className="accept" onClick={() => decide(r, true)}>
                Accept
              </button>
              <button className="reject" onClick={() => decide(r, false)}>
                Reject
              </button>
            </div>
          </li>
        ))}
      </ul>
      {!queue.length && scenario && <p>Queue empty for this scenario.</p>}
    </main>
  );
}
