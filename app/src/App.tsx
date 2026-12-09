import { useEffect, useRef, useState } from "react";
import { api, ModelState, on, Settings, SetupState, UpdateState } from "./api";
import { Chat } from "./Chat";
import { Band, Logo } from "./components";
import { Home } from "./Home";
import { Setup } from "./Setup";
import { UpdateBar } from "./Update";

const STATE_WORDS: Record<ModelState["status"], string> = {
  stopped: "Not loaded",
  starting: "Loading",
  ready: "Ready",
  stopping: "Unloading",
  error: "Needs attention",
};

export default function App() {
  const [setup, setSetup] = useState<SetupState | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [model, setModel] = useState<ModelState | null>(null);
  const [update, setUpdate] = useState<UpdateState | null>(null);
  const [tab, setTab] = useState<"home" | "chat">("home");
  const [showSetup, setShowSetup] = useState(true);
  const saveTimer = useRef<number>(0);

  useEffect(() => {
    api.setupState().then((s) => {
      setSetup(s);
      setShowSetup(!s.installed);
    });
    api.settings().then(setSettings);
    api.modelState().then(setModel);
    api.updateState().then(setUpdate);
    const offSetup = on<SetupState>("setup", setSetup);
    const offModel = on<ModelState>("model", setModel);
    const offUpdate = on<UpdateState>("update", setUpdate);
    return () => {
      offSetup();
      offModel();
      offUpdate();
    };
  }, []);

  function changeSettings(next: Settings) {
    setSettings(next);
    clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => api.saveSettings(next), 250);
  }

  if (!setup || !settings || !model) return <div className="app" />;

  const inSetup = showSetup || !setup.installed;

  return (
    <div className="app">
      <Band thin value={1} />
      <header className="top">
        <div className="brand">
          <Logo />
          ezllama
        </div>
        {!inSetup && (
          <>
            <nav className="tabs" role="tablist">
              <button className="tab" role="tab" aria-selected={tab === "home"} onClick={() => setTab("home")}>
                Model
              </button>
              <button className="tab" role="tab" aria-selected={tab === "chat"} onClick={() => setTab("chat")}>
                Chat
              </button>
            </nav>
            <div className="state" role="status">
              <span className={"dot " + model.status} />
              {STATE_WORDS[model.status]}
            </div>
          </>
        )}
      </header>
      {!inSetup && update && <UpdateBar update={update} />}
      <main className="view">
        {inSetup ? (
          <Setup state={setup} onDone={() => setShowSetup(false)} />
        ) : (
          <>
            <div hidden={tab !== "home"} style={{ height: "100%" }}>
              <Home model={model} settings={settings} onSettings={changeSettings} active={tab === "home"} update={update} />
            </div>
            <div hidden={tab !== "chat"} style={{ height: "100%" }}>
              <Chat model={model} vision={settings.vision} onGoHome={() => setTab("home")} />
            </div>
          </>
        )}
      </main>
    </div>
  );
}
