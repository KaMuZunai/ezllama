import { useEffect, useState } from "react";
import { api, SetupState, Step, SystemInfo } from "./api";
import { Band, bytes, duration } from "./components";

export function Setup({ state, onDone }: { state: SetupState; onDone: () => void }) {
  const [pc, setPc] = useState<SystemInfo | null>(null);
  useEffect(() => {
    api.systemInfo().then(setPc);
  }, []);

  const started = state.running || state.steps.some((s) => s.status !== "pending");
  const failed = state.steps.find((s) => s.status === "error");
  const blocked = !!pc && pc.problems.length > 0;

  async function changeFolder() {
    const dir = await api.chooseDataDir();
    if (dir) setPc(await api.systemInfo());
  }

  return (
    <div className="setup">
      <header>
        <h1>
          {state.installed
            ? "Everything is installed"
            : state.upgrade
              ? "Updating the engine"
              : started
                ? "Setting up your AI"
                : "Run an AI on this PC"}
        </h1>
        <p className="lede">
          {state.installed
            ? "The model is on this PC and ready to load."
            : state.upgrade
              ? "This version answers about one and a half times as fast. The model you downloaded is kept; getting it ready for the new engine takes a few minutes."
              : "ezllama installs Qwen4 35B, a model that chats, writes code and reads pictures. It runs on your graphics card, and nothing you type leaves this PC."}
        </p>
      </header>

      {pc && !started && (
        <dl className="pc">
          <dt>Graphics card</dt>
          <dd>{pc.gpuName ?? "No NVIDIA card found"}</dd>
          <Mark ok={!!pc.gpuName && pc.vramMb >= 11000} text={pc.gpuName ? (pc.vramMb / 1024).toFixed(0) + " GB" : "Needed"} />
          <dt>Memory</dt>
          <dd>{(pc.ramMb / 1024).toFixed(0)} GB of RAM</dd>
          <Mark ok={pc.ramMb >= 30000} warn={pc.ramMb >= 22000} text={pc.ramMb >= 30000 ? "Enough" : "Tight"} />
          <dt>Free space</dt>
          <dd>
            {pc.diskFreeGb.toFixed(0)} GB in <span className="muted">{pc.dataDir}</span>
          </dd>
          <Mark ok={pc.diskFreeGb >= state.diskGb} text={pc.diskFreeGb >= state.diskGb ? "Enough" : `Needs ${state.diskGb} GB`} />
        </dl>
      )}

      {pc?.problems.map((p) => (
        <div className="notice" key={p}>
          <strong>This PC can't run it yet</strong>
          {p}
        </div>
      ))}
      {!started &&
        pc?.warnings.map((w) => (
          <div className="notice warn" key={w}>
            {w}
          </div>
        ))}

      {started && (
        <ol className="steps">
          {state.steps.map((s, i) => (
            <StepRow key={s.id} step={s} n={i + 1} />
          ))}
        </ol>
      )}

      <div className="row">
        {state.installed ? (
          <button className="btn big" onClick={onDone}>
            Open ezllama
          </button>
        ) : state.running ? (
          <>
            <button className="btn quiet" onClick={() => api.cancelSetup()}>
              Pause
            </button>
            <span className="muted small">You can close this window. The download carries on in the tray.</span>
          </>
        ) : (
          <>
            <button className="btn big" disabled={!pc || blocked} onClick={() => api.startSetup()}>
              {failed ? "Try again" : started ? "Continue" : "Install"}
            </button>
            {!started && (
              <span className="muted small">
                Downloads about {state.downloadGb} GB. It picks up where it stopped if you pause.{" "}
                <button className="link" onClick={changeFolder}>
                  Change folder
                </button>
              </span>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function Mark({ ok, warn, text }: { ok: boolean; warn?: boolean; text: string }) {
  return <span className={"mark" + (ok ? "" : warn ? " warn" : " bad")}>{text}</span>;
}

function StepRow({ step, n }: { step: Step; n: number }) {
  const running = step.status === "running";
  return (
    <li className={"step " + step.status}>
      <span className="n">{step.status === "done" ? "✓" : n}</span>
      <span className="t">{step.title}</span>
      <span className="d">
        {step.status === "done" ? "Done" : running ? step.detail : step.bytesDone > 0 ? `Paused at ${bytes(step.bytesDone)}` : ""}
      </span>
      {running && (
        <div className="more">
          <Band value={step.progress} label={step.title} />
          {step.bytesTotal > 0 && (
            <div className="figures num">
              <span>
                {bytes(step.bytesDone)} of {bytes(step.bytesTotal)}
              </span>
              <span>
                {step.speed > 0 && bytes(step.speed) + "/s"}
                {step.etaS != null && step.speed > 0 && ", " + duration(step.etaS) + " left"}
              </span>
            </div>
          )}
        </div>
      )}
      {step.status === "error" && (
        <div className="more">
          <span className="err">{step.error}</span>
        </div>
      )}
    </li>
  );
}
