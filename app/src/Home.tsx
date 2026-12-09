import { useEffect, useRef, useState } from "react";
import { api, CONTEXT_STEPS, ModelState, Settings, Stats, UpdateState } from "./api";
import { Band, KnotSlider, Meter, Option, Segmented, Switch, tokens } from "./components";
import { UpdateLine } from "./Update";

const PAGES_PER_TOKEN = 0.75 / 300; // a token is about 3/4 of a word, a page about 300 words

export function Home(props: {
  model: ModelState;
  settings: Settings;
  onSettings: (s: Settings) => void;
  active: boolean; // the Model tab is the one showing
  update: UpdateState | null;
}) {
  const { model, settings, onSettings, active, update } = props;
  const [stats, setStats] = useState<Stats | null>(null);
  const [more, setMore] = useState(false);
  const [copied, setCopied] = useState<"" | "url" | "key">("");
  const copyTimer = useRef<number>(0);

  useEffect(() => {
    if (!active) return;
    let live = true;
    // the backend answers null while the window is hidden in the tray: the last numbers stay
    const tick = () => api.stats().then((s) => live && s && setStats(s)).catch(() => {});
    tick();
    const t = setInterval(tick, 2000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, [active]);

  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => onSettings({ ...settings, [key]: value });
  const busy = model.status === "starting" || model.status === "stopping";
  const on = model.status === "ready";
  const url = `http://127.0.0.1:${model.port}/v1`;
  const pages = Math.round((settings.context * PAGES_PER_TOKEN) / 10) * 10;

  function copy(what: "url" | "key") {
    navigator.clipboard.writeText(what === "url" ? url : settings.apiKey);
    setCopied(what);
    clearTimeout(copyTimer.current);
    copyTimer.current = window.setTimeout(() => setCopied(""), 1500);
  }

  async function newKey() {
    onSettings(await api.newApiKey());
  }

  return (
    <div className="home">
      <section className="engine">
        <div>
          <h2>Qwen4 35B</h2>
          <p className="sub">Chats, writes code and reads pictures. Runs only on this PC.</p>
        </div>

        <div className="power">
          {on || model.status === "stopping" ? (
            <button className="btn big quiet" disabled={busy} onClick={() => api.unloadModel()}>
              Unload model
            </button>
          ) : (
            <button className="btn big" disabled={busy} onClick={() => api.loadModel()}>
              {model.status === "starting" ? "Loading" : "Load model"}
            </button>
          )}
          {model.status === "starting" && <Band value={null} label="Loading the model" />}
          {model.status === "starting" && (
            <p className="msg">The PC can feel slow for a minute while the model loads. That is normal.</p>
          )}
          <p className="msg" role="status">
            {model.status === "error"
              ? ""
              : model.status === "starting"
                ? model.message || "Loading the model. This takes about a minute."
                : on
                  ? (model.note ? "Loaded." : `Loaded with ${tokens(model.context)} of memory.`) +
                    " Unload it before you play, so your games get the graphics card back."
                  : "Not loaded. Your graphics card is free for games."}
          </p>
          {on && model.note && <div className="notice warn">{model.note}</div>}
          {model.status === "error" && (
            <div className="notice">
              <strong>The model didn't start</strong>
              {model.error}{" "}
              <button className="link" onClick={() => api.openLog()}>
                Open the log
              </button>
            </div>
          )}
        </div>

        {stats && (
          <div className="meters">
            <Meter label="Graphics memory" used={stats.vramUsedMb / 1024} total={stats.vramTotalMb / 1024} unit="GB" />
            <Meter label="RAM" used={stats.ramUsedMb / 1024} total={stats.ramTotalMb / 1024} unit="GB" />
            {on && (
              <div className="meter">
                <div className="head">
                  <span>Writing speed</span>
                  <span className="num">
                    {stats.tokensPerS != null ? stats.tokensPerS.toFixed(0) + " tokens a second" : "Waiting for a question"}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        <div className="connect">
          <span className="muted">Use it from other apps (they call it an OpenAI-compatible server)</span>
          <div className="addr">
            <span className="what">Address</span>
            <code>{url}</code>
            <button onClick={() => copy("url")}>{copied === "url" ? "Copied" : "Copy"}</button>
          </div>
          <div className="addr">
            <span className="what">API key</span>
            <code>{settings.apiKey}</code>
            <button onClick={() => copy("key")}>{copied === "key" ? "Copied" : "Copy"}</button>
            <button onClick={newKey} title="Replace the key with a new one">
              New
            </button>
          </div>
        </div>
      </section>

      <section>
        <div className="settings">
          {model.needsReload && on && (
            <div className="reload">
              <span>These changes apply the next time the model loads.</span>
              <button className="btn" onClick={() => api.loadModel()}>
                Reload now
              </button>
            </div>
          )}

          <div className="field">
            <div className="label">
              <span>Memory</span>
              <span className="value">{tokens(settings.context)} tokens</span>
            </div>
            <p className="hint">
              How much of the conversation the model keeps in mind, about {pages.toLocaleString()} pages of text. 1M is
              the most this model can hold. When the PC is short of free RAM, the model loads with as much as fits.
            </p>
            <KnotSlider
              snap
              label="Memory in tokens"
              knots={CONTEXT_STEPS.map((v) => ({ value: v, label: tokens(v), best: v === 1048576 }))}
              value={settings.context}
              onChange={(v) => set("context", v)}
            />
          </div>

          <div className="field">
            <div className="label">
              <span>Creativity</span>
              <span className="value">{settings.temperature.toFixed(1)}</span>
            </div>
            <p className="hint">
              Also called temperature. Lower gives steadier, more predictable answers; higher gives more varied ones.
              1.0 is what the model's makers recommend.
            </p>
            <KnotSlider
              label="Creativity"
              step={0.1}
              knots={[
                { value: 0, label: "0" },
                { value: 0.5, label: "0.5" },
                { value: 1, label: "1.0", best: true },
                { value: 1.5, label: "1.5" },
                { value: 2, label: "2.0" },
              ]}
              value={settings.temperature}
              onChange={(v) => set("temperature", Math.round(v * 10) / 10)}
            />
          </div>

          <div className="field">
            <div className="label">
              <span>Thinking</span>
            </div>
            <p className="hint">How long the model reasons before it answers. More thinking is slower and better on hard questions.</p>
            <Segmented
              label="Thinking"
              options={[
                { value: "off", label: "Off" },
                { value: "low", label: "Quick" },
                { value: "high", label: "Thorough" },
                { value: "xhigh", label: "Maximum" },
              ]}
              value={settings.thinking}
              onChange={(v) => set("thinking", v)}
            />
          </div>

          <div>
            <button className="more-toggle" aria-expanded={more} onClick={() => setMore(!more)}>
              <svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true">
                <path d="M2 1l6 5-6 5z" fill="currentColor" />
              </svg>
              More options
            </button>
            {more && (
              <div className="more" style={{ marginTop: 14 }}>
                <Option title="Read pictures" note="Lets you attach images in the chat. Uses a little more graphics memory.">
                  <Switch on={settings.vision} onChange={(v) => set("vision", v)} label="Read pictures" />
                </Option>
                <Option title="Load the model when ezllama opens">
                  <Switch on={settings.autoLoad} onChange={(v) => set("autoLoad", v)} label="Load the model when ezllama opens" />
                </Option>
                <Option title="Open ezllama when the PC starts" note="It waits in the tray, next to the clock.">
                  <Switch on={settings.autostart} onChange={(v) => set("autostart", v)} label="Open ezllama when the PC starts" />
                </Option>
                <Option title="Keep running when the window is closed" note="Closing the window hides ezllama in the tray. Right-click its icon there to quit.">
                  <Switch on={settings.closeToTray} onChange={(v) => set("closeToTray", v)} label="Keep running when the window is closed" />
                </Option>
                <Option
                  title="Require the API key"
                  note="Off: apps can send any key, and the one shown works too. On: only that key is accepted."
                >
                  <Switch on={settings.requireKey} onChange={(v) => set("requireKey", v)} label="Require the API key" />
                </Option>
                <Option title="Top-P" note="Recommended 0.95">
                  <input
                    type="number" min={0.05} max={1} step={0.05} value={settings.topP} aria-label="Top-P"
                    onChange={(e) => set("topP", clamp(Number(e.target.value), 0.05, 1))}
                  />
                </Option>
                <Option title="Top-K" note="Recommended 20">
                  <input
                    type="number" min={1} max={200} step={1} value={settings.topK} aria-label="Top-K"
                    onChange={(e) => set("topK", Math.round(clamp(Number(e.target.value), 1, 200)))}
                  />
                </Option>
                <UpdateLine update={update} />
                <Option title="Files and logs">
                  <button className="link" onClick={() => api.openDataDir()}>
                    Open folder
                  </button>
                </Option>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}

function clamp(v: number, lo: number, hi: number) {
  return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : lo;
}
