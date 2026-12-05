import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";

// a desktop app, not a web page: no browser context menu outside text the person can select
window.addEventListener("contextmenu", (e) => {
  const t = e.target as HTMLElement;
  if (!t.closest("textarea, input, .msg, code, .notice, .err")) e.preventDefault();
});

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
