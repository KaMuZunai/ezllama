import { ReactNode } from "react";

/** The woven band: every progress bar in the app. `value` 0..1, or null while the amount of work is unknown. */
export function Band({ value, thin, label }: { value: number | null; thin?: boolean; label?: string }) {
  const pct = value == null ? 0 : Math.max(0, Math.min(1, value)) * 100;
  return (
    <div
      className={"band" + (thin ? " thin" : "") + (value == null ? " unknown" : "")}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value == null ? undefined : Math.round(pct)}
    >
      {!thin && <i style={{ width: pct + "%" }} />}
    </div>
  );
}

export function Logo() {
  // a llama's head, cut like a weaving motif
  return (
    <svg viewBox="0 0 13 13" shapeRendering="crispEdges" aria-hidden="true">
      <path fill="#f4ecdf" d="M3 0h1v2h2V0h1v2h1v1h1v3h3v1h1v2h-1v1H9V9H8v4H4V9H3V6H2V3h1z" />
      <path fill="#1e1721" d="M4 4h1v1H4zM7 4h1v1H7z" />
      <path fill="#d9477f" d="M4 10h4v1H4z" />
      <path fill="#f0b23c" d="M4 11h4v1H4z" />
    </svg>
  );
}

type Knot = { value: number; label?: string; best?: boolean };

/** A slider that only stops at its knots (`snap`), or moves freely between min and max with knots as landmarks. */
export function KnotSlider(props: {
  knots: Knot[];
  value: number;
  onChange: (v: number) => void;
  snap?: boolean;
  step?: number;
  label: string;
}) {
  const { knots, value, onChange, snap, step, label } = props;
  const min = knots[0].value;
  const max = knots[knots.length - 1].value;
  const index = Math.max(0, knots.findIndex((k) => k.value >= value));
  const pos = (v: number) =>
    snap ? knots.findIndex((k) => k.value === v) / (knots.length - 1) : (v - min) / (max - min);
  const at = snap ? index / (knots.length - 1) : pos(value);
  return (
    <div className="slider">
      <input
        type="range"
        aria-label={label}
        min={snap ? 0 : min}
        max={snap ? knots.length - 1 : max}
        step={snap ? 1 : step}
        value={snap ? index : value}
        onChange={(e) => onChange(snap ? knots[Number(e.target.value)].value : Number(e.target.value))}
      />
      <div className="thread">
        <i style={{ width: at * 100 + "%" }} />
      </div>
      <div className="knots">
        {knots.map((k) => (
          <div
            key={k.value}
            className={"knot" + (pos(k.value) <= at + 1e-9 ? " on" : "") + (k.best ? " best" : "")}
            style={{ left: pos(k.value) * 100 + "%" }}
          >
            {k.label && <span>{k.label}</span>}
          </div>
        ))}
      </div>
      <div className="thumb" style={{ left: `calc(9px + (100% - 18px) * ${at})` }} />
    </div>
  );
}

export function Segmented<T extends string>(props: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div className="seg" role="group" aria-label={props.label}>
      {props.options.map((o) => (
        <button key={o.value} aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Switch({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label: string }) {
  return <button className="switch" role="switch" aria-checked={on} aria-label={label} onClick={() => onChange(!on)} />;
}

export function Option({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <div className="opt">
      <b>{title}</b>
      <div className="ctl">{children}</div>
      {note && <small>{note}</small>}
    </div>
  );
}

export function Meter({ label, used, total, unit }: { label: string; used: number; total: number; unit: string }) {
  const f = total > 0 ? used / total : 0;
  return (
    <div className="meter">
      <div className="head">
        <span>{label}</span>
        <span className="num">
          {used.toFixed(1)} of {total.toFixed(0)} {unit}
        </span>
      </div>
      <div className="track">
        <i className={f > 0.9 ? "high" : ""} style={{ width: Math.min(100, f * 100) + "%" }} />
      </div>
    </div>
  );
}

export function bytes(n: number): string {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(0) + " MB";
  return (n / 1e3).toFixed(0) + " KB";
}

export function duration(s: number): string {
  if (s < 60) return "less than a minute";
  const m = Math.round(s / 60);
  if (m < 60) return m + " min";
  return Math.floor(m / 60) + " h " + (m % 60) + " min";
}

export function tokens(n: number): string {
  if (n >= 1048576) return (n / 1048576).toFixed(n % 1048576 ? 1 : 0) + "M";
  return Math.round(n / 1024) + "K";
}
