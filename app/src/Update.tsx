import { useState } from "react";
import { api, UpdateState } from "./api";
import { Band } from "./components";

/** What a newer version is called: the app's number, or "an engine update" when only the engine is newer. */
function name(u: UpdateState) {
  return u.appVersion ? `ezllama ${u.appVersion}` : "An engine update";
}

function size(mb: number) {
  return mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.max(1, Math.round(mb))} MB`;
}

/** The strip under the header: says that an update is there, runs it, and shows how far it is. */
export function UpdateBar({ update: u }: { update: UpdateState }) {
  const [later, setLater] = useState<string | null>(null);
  const busy = u.status === "updating" || u.status === "restarting";
  const available = u.appVersion != null || u.engine;
  if (!busy && !available) return null;
  // "Later" holds for this version, in this run of the app
  const what = `${u.appVersion ?? ""}/${u.engine}`;
  if (!busy && later === what) return null;

  if (busy) {
    return (
      <div className="update busy" role="status">
        <div className="update-text">
          <b>{u.status === "restarting" ? "Installing the update" : "Updating"}</b>
          <span>{u.detail}</span>
        </div>
        <Band value={u.status === "restarting" ? null : u.progress} label="Update progress" />
      </div>
    );
  }

  // what pressing the button does: everything this app can install itself
  const installs = u.engine || (u.appVersion != null && u.appInstallable);
  const byHand = u.appVersion != null && !u.appInstallable;
  return (
    <div className={"update" + (u.error ? " failed" : "")} role="status">
      <div className="update-text">
        <b>{name(u)} is available</b>
        <span>
          {u.error
            ? u.error
            : [
                u.notes,
                installs ? `Updating unloads the model. ${size(u.downloadMb)} to download.` : "",
                byHand ? "The new version comes from the download page." : "",
              ]
                .filter(Boolean)
                .join(" ")}
        </span>
      </div>
      <div className="update-acts">
        <button className="link" onClick={() => setLater(what)}>
          Later
        </button>
        {byHand && (
          <button className={"btn" + (installs ? " quiet" : "")} onClick={() => api.openUpdatePage()}>
            Open the download page
          </button>
        )}
        {installs && (
          <button className="btn" onClick={() => api.applyUpdate()}>
            {u.error ? "Try again" : u.appVersion && u.appInstallable ? "Update now" : "Update the engine"}
          </button>
        )}
      </div>
    </div>
  );
}

/** The line under More options: the version, and a look for a newer one on request. */
export function UpdateLine({ update: u }: { update: UpdateState | null }) {
  if (!u) return null;
  const available = u.appVersion != null || u.engine;
  const says =
    u.status === "checking"
      ? "Looking for updates"
      : u.status !== "idle"
        ? "Updating"
        : u.error && !available
          ? u.error
          : available
            ? `${name(u)} is available.`
            : u.checked
              ? "This is the newest version."
              : "";
  return (
    <div className="opt">
      <b>ezllama {u.current}</b>
      <div className="ctl">
        <button className="link" disabled={u.status !== "idle"} onClick={() => api.checkUpdates()}>
          Check for updates
        </button>
      </div>
      {says && <small role="status">{says}</small>}
    </div>
  );
}
