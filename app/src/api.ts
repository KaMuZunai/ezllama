// The bridge to the Rust side. In a plain browser (vite dev without Tauri) a small simulation stands in, so the
// screens can be looked at without the app shell.
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type SystemInfo = {
  gpuName: string | null;
  vramMb: number;
  driver: string | null;
  ramMb: number;
  cpu: string;
  diskFreeGb: number;
  dataDir: string;
  os: string;
  problems: string[]; // things that stop the install
  warnings: string[]; // things worth knowing
};

export type StepStatus = "pending" | "running" | "done" | "error";
export type Step = {
  id: string;
  title: string;
  status: StepStatus;
  detail: string;
  progress: number | null; // 0..1, null = unknown
  bytesDone: number;
  bytesTotal: number;
  speed: number; // bytes per second
  etaS: number | null;
  error: string | null;
};
export type SetupState = { installed: boolean; upgrade: boolean; running: boolean; steps: Step[]; downloadGb: number; diskGb: number };

export type Thinking = "off" | "low" | "high" | "xhigh";
export type Settings = {
  context: number;
  temperature: number;
  topP: number;
  topK: number;
  thinking: Thinking;
  vision: boolean;
  autoLoad: boolean;
  autostart: boolean;
  closeToTray: boolean;
  port: number;
  apiKey: string;
  requireKey: boolean;
};

export type ModelStatus = "stopped" | "starting" | "ready" | "stopping" | "error";
export type ModelState = {
  status: ModelStatus;
  message: string;
  error: string | null;
  port: number;
  context: number; // the context the running model was loaded with
  needsReload: boolean; // settings changed since it was loaded
  note: string; // something to know about this load, e.g. a smaller memory than asked
};

export type Stats = {
  vramUsedMb: number;
  vramTotalMb: number;
  ramUsedMb: number;
  ramTotalMb: number;
  tokensPerS: number | null;
  busy: boolean;
};

export type UpdateState = {
  current: string; // the version that is running
  status: "idle" | "checking" | "updating" | "restarting";
  appVersion: string | null; // a newer app version
  appInstallable: boolean; // this app can install it itself (Windows)
  engine: boolean; // a newer engine package
  notes: string;
  downloadMb: number;
  detail: string; // while updating: what is happening
  progress: number | null;
  error: string | null;
  checked: boolean; // a check reached the server since the app started
  page: string;
};

export type ChatPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string } };
export type ChatMessage = { role: "system" | "user" | "assistant"; content: string | ChatPart[] };
export type ChatEvent =
  | { id: string; kind: "thinking"; text: string }
  | { id: string; kind: "text"; text: string }
  | { id: string; kind: "done"; tokens: number; tokensPerS: number | null; stopped: boolean }
  | { id: string; kind: "error"; message: string };

export const CONTEXT_STEPS = [16384, 32768, 65536, 131072, 262144, 524288, 1048576];

export const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export function call<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  return inTauri ? invoke<T>(cmd, args) : mockCall<T>(cmd, args);
}

export function on<T>(event: string, cb: (payload: T) => void): () => void {
  if (!inTauri) return mockOn(event, cb as (p: unknown) => void);
  let off: (() => void) | null = null;
  let dead = false;
  listen<T>(event, (e) => cb(e.payload)).then((un) => {
    if (dead) un();
    else off = un;
  });
  return () => {
    dead = true;
    off?.();
  };
}

export const api = {
  systemInfo: () => call<SystemInfo>("system_info"),
  setupState: () => call<SetupState>("setup_state"),
  startSetup: () => call<void>("start_setup"),
  cancelSetup: () => call<void>("cancel_setup"),
  chooseDataDir: () => call<string | null>("choose_data_dir"),
  settings: () => call<Settings>("get_settings"),
  saveSettings: (settings: Settings) => call<void>("save_settings", { settings }),
  newApiKey: () => call<Settings>("new_api_key"),
  modelState: () => call<ModelState>("model_state"),
  loadModel: () => call<void>("load_model"),
  unloadModel: () => call<void>("unload_model"),
  stats: () => call<Stats | null>("stats"),
  chat: (id: string, messages: ChatMessage[]) => call<void>("chat_send", { id, messages }),
  chatStop: (id: string) => call<void>("chat_stop", { id }),
  openDataDir: () => call<void>("open_data_dir"),
  openLog: () => call<void>("open_log"),
  updateState: () => call<UpdateState>("update_state"),
  checkUpdates: () => call<void>("check_updates"),
  applyUpdate: () => call<void>("apply_update"),
  openUpdatePage: () => call<void>("open_update_page"),
};

// ---------------------------------------------------------------------------------------------------------------
// The browser simulation (never part of the real app's behaviour).

const listeners = new Map<string, Set<(p: unknown) => void>>();
function emit(event: string, payload: unknown) {
  listeners.get(event)?.forEach((cb) => cb(payload));
}
function mockOn(event: string, cb: (p: unknown) => void) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event)!.add(cb);
  return () => listeners.get(event)?.delete(cb);
}

const q = new URLSearchParams(typeof location !== "undefined" ? location.search : "");
const mockSteps = (): Step[] =>
  [
    ["engine", "Engine"],
    ["runtime", "Helper files"],
    ["model", "AI model"],
    ["prepare", "Getting the model ready"],
  ].map(([id, title]) => ({
    id, title, status: "pending" as StepStatus, detail: "", progress: null, bytesDone: 0, bytesTotal: 0, speed: 0,
    etaS: null, error: null,
  }));
const mock = {
  setup: { installed: q.get("view") !== "setup", upgrade: q.get("upgrade") === "1", running: q.get("upgrade") === "1", steps: mockSteps(), downloadGb: 36, diskGb: 60 } as SetupState,
  settings: {
    context: 1048576, temperature: 1.0, topP: 0.95, topK: 20, thinking: "high", vision: true,
    autoLoad: false, autostart: false, closeToTray: true, port: 8080,
    apiKey: "ez-3f9a1c7e52b84d0e9a6f1b2c3d4e5f60", requireKey: false,
  } as Settings,
  model: {
    status: (q.get("model") as ModelStatus) || "stopped", message: "", error: null, port: 8080, context: 1048576,
    needsReload: false, note: q.get("note") ?? "",
  } as ModelState,
};
// ?update=app | engine | both | page (an app version this build cannot install itself) | busy | error
const mockUpdate: UpdateState = {
  current: "0.1.1", status: "idle", appVersion: null, appInstallable: true, engine: false, notes: "", downloadMb: 0,
  detail: "", progress: null, error: null, checked: false, page: "",
};
{
  const u = q.get("update");
  if (u === "app" || u === "both" || u === "page" || u === "busy" || u === "error") {
    Object.assign(mockUpdate, {
      appVersion: "0.2.0", notes: "Long conversations are read correctly now, and the model loads faster.", downloadMb: 3,
    });
  }
  if (u === "engine" || u === "both") Object.assign(mockUpdate, { engine: true, downloadMb: mockUpdate.downloadMb + 758 });
  if (u === "page") mockUpdate.appInstallable = false;
  if (u === "busy") Object.assign(mockUpdate, { status: "updating", detail: "Downloading the engine", progress: 0.37 });
  if (u === "error") mockUpdate.error = "The update didn't finish: the update server could not be reached. Is this PC online?";
}

if (q.get("view") === "setup" && q.get("at")) {
  const at = Number(q.get("at"));
  mock.setup.running = true;
  mock.setup.steps.forEach((s, i) => {
    if (i < at) Object.assign(s, { status: "done", detail: "Done" });
    if (i === at)
      Object.assign(s, {
        status: "running", detail: "Qwen4 35B, part 1 of 4", progress: 0.42, bytesDone: 15.1e9, bytesTotal: 36e9,
        speed: 31.5e6, etaS: 664,
      });
  });
}

async function mockCall<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const r = (v: unknown) => v as T;
  switch (cmd) {
    case "system_info":
      return r({
        gpuName: "NVIDIA GeForce RTX 5060 Ti", vramMb: 16311, driver: "581.42", ramMb: 32606,
        cpu: "AMD Ryzen 7 9700X 8-Core Processor", diskFreeGb: 412, dataDir: "C:\\Users\\you\\AppData\\Local\\ezllama",
        os: "windows", problems: [], warnings: [],
      } satisfies SystemInfo);
    case "setup_state":
      return r(structuredClone(mock.setup));
    case "start_setup": {
      mock.setup.running = true;
      let i = 0, p = 0;
      const tick = () => {
        const s = mock.setup.steps[i];
        if (!s) {
          mock.setup.running = false;
          mock.setup.installed = true;
          emit("setup", structuredClone(mock.setup));
          return;
        }
        p += 0.04;
        Object.assign(s, {
          status: "running", progress: Math.min(p, 1), detail: "Working", bytesDone: p * 36e9, bytesTotal: 36e9,
          speed: 28e6, etaS: Math.round((1 - p) * 900),
        });
        if (p >= 1) {
          Object.assign(s, { status: "done", detail: "Done", progress: 1 });
          i++;
          p = 0;
        }
        emit("setup", structuredClone(mock.setup));
        setTimeout(tick, 120);
      };
      tick();
      return r(undefined);
    }
    case "cancel_setup":
      mock.setup.running = false;
      return r(undefined);
    case "get_settings":
      return r({ ...mock.settings });
    case "save_settings":
      mock.settings = { ...(args!.settings as Settings) };
      if (mock.model.status === "ready") {
        mock.model.needsReload = mock.settings.context !== mock.model.context;
        emit("model", { ...mock.model });
      }
      return r(undefined);
    case "new_api_key":
      mock.settings.apiKey = "ez-" + crypto.randomUUID().replace(/-/g, "");
      return r({ ...mock.settings });
    case "model_state":
      return r({ ...mock.model });
    case "load_model":
      mock.model = { ...mock.model, status: "starting", message: "Loading the model into memory", error: null };
      emit("model", { ...mock.model });
      setTimeout(() => {
        mock.model = { ...mock.model, status: "ready", message: "", context: mock.settings.context, needsReload: false };
        emit("model", { ...mock.model });
      }, 2500);
      return r(undefined);
    case "unload_model":
      mock.model = { ...mock.model, status: "stopped", message: "" };
      emit("model", { ...mock.model });
      return r(undefined);
    case "stats":
      return r({
        vramUsedMb: mock.model.status === "ready" ? 14820 : 1340, vramTotalMb: 16311,
        ramUsedMb: mock.model.status === "ready" ? 21900 : 7400, ramTotalMb: 32606,
        tokensPerS: mock.model.status === "ready" ? 46.3 : null, busy: false,
      } satisfies Stats);
    case "chat_send": {
      const id = args!.id as string;
      const words = "Sure. A llama is a domesticated South American camelid, kept for its wool and as a pack animal. They are social, curious, and they hum to each other.".split(" ");
      let i = 0;
      emit("chat", { id, kind: "thinking", text: "The user asks about llamas. A short, friendly answer fits." });
      const t = setInterval(() => {
        if (i >= words.length) {
          clearInterval(t);
          emit("chat", { id, kind: "done", tokens: 41, tokensPerS: 46.3, stopped: false });
          return;
        }
        emit("chat", { id, kind: "text", text: words[i++] + " " });
      }, 40);
      return r(undefined);
    }
    case "update_state":
      return r({ ...mockUpdate });
    case "check_updates":
      Object.assign(mockUpdate, { status: "checking" });
      emit("update", { ...mockUpdate });
      setTimeout(() => {
        Object.assign(mockUpdate, { status: "idle", checked: true });
        emit("update", { ...mockUpdate });
      }, 900);
      return r(undefined);
    case "apply_update": {
      let p = 0;
      const t = setInterval(() => {
        p += 0.05;
        Object.assign(mockUpdate, { status: "updating", detail: "Downloading the engine", progress: Math.min(p, 1), error: null });
        if (p >= 1) {
          clearInterval(t);
          Object.assign(mockUpdate, { status: "idle", engine: false, appVersion: null, detail: "", progress: null });
        }
        emit("update", { ...mockUpdate });
      }, 150);
      return r(undefined);
    }
    default:
      return r(null);
  }
}
