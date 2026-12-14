// Optional override when hosting `web/` separately on Cloudflare Pages.
// Leave empty ("") when served directly by FastAPI.
// Example: window.REGIMERADAR_API_BASE = "https://regimeradar-api.up.railway.app";
window.REGIMERADAR_API_BASE = window.REGIMERADAR_API_BASE || "";

window.rrApiUrl = function (path) {
  const base = (window.REGIMERADAR_API_BASE || "").replace(/\/+$/, "");
  return base ? base + path : path;
};

window.rrWsUrl = function (path) {
  const base = (window.REGIMERADAR_API_BASE || "").replace(/\/+$/, "");
  if (base) {
    return base.replace(/^http:/, "ws:").replace(/^https:/, "wss:") + path;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
};
