// Unleak browser extension: the background worker. It talks to the user's own Unleak
// server (the content script never does), so the server needs no CORS opening.

const DEFAULTS = {server: "http://localhost:8000", onError: "ask", allSites: false};
const AI_SITES = chrome.runtime.getManifest().content_scripts[0].matches;
const JOB_TIMEOUT_MS = 15 * 60 * 1000;

async function settings() {
  return {...DEFAULTS, ...(await chrome.storage.sync.get(DEFAULTS))};
}

// ---- every website, when the user asks for it --------------------------------------

async function syncSites() {
  const {allSites} = await settings();
  const registered = await chrome.scripting.getRegisteredContentScripts({ids: ["unleak-all"]});
  if (allSites && !registered.length) {
    await chrome.scripting.registerContentScripts([{
      id: "unleak-all", matches: ["<all_urls>"], excludeMatches: AI_SITES, js: ["content.js"],
      runAt: "document_start", allFrames: true,
    }]);
  } else if (!allSites && registered.length) {
    await chrome.scripting.unregisterContentScripts({ids: ["unleak-all"]});
  }
}

chrome.runtime.onInstalled.addListener(() => syncSites());
chrome.runtime.onStartup.addListener(() => syncSites());
chrome.storage.onChanged.addListener((changes) => {
  if ("allSites" in changes) syncSites();
});

// ---- redaction --------------------------------------------------------------------------

const EXT = {
  "application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/tiff": "tif",
  "video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm", "video/x-matroska": "mkv",
};

function renamed(name, type) {
  // HEIC comes back as PNG: the name follows the content, the rest of it stays.
  const want = EXT[type];
  if (!want) return name;
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
  if (ext === want || (want === "jpg" && ext === "jpeg") || (want === "tif" && ext === "tiff")) return name;
  return `${dot > 0 ? name.slice(0, dot) : name}.${want}`;
}

function dataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function detail(response) {
  try {
    const body = await response.json();
    return typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    return `HTTP ${response.status}`;
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function viaJob(server, blob, name) {
  const form = new FormData();
  form.append("file", blob, name);
  let r = await fetch(`${server}/v1/jobs`, {method: "POST", body: form});
  if (!r.ok) return {refused: await detail(r), status: r.status};
  let job = await r.json();
  const until = Date.now() + JOB_TIMEOUT_MS;
  let wait = 1000;
  while (!["ready", "failed", "expired", "destroyed"].includes(job.state)) {
    if (Date.now() > until) throw new Error("the Unleak server took too long");
    await sleep(wait);
    wait = Math.min(wait * 1.5, 5000);
    r = await fetch(`${server}/v1/jobs/${job.id}`);
    if (!r.ok) throw new Error(await detail(r));
    job = await r.json();
  }
  if (job.state !== "ready") return {refused: job.error || `the job ${job.state}`, status: 422};
  r = await fetch(`${server}${job.download}`);
  if (!r.ok) throw new Error(await detail(r));
  return {blob: await r.blob(), edits: job.summary ? job.summary.edits : null};
}

async function redact({name, data}) {
  const {server} = await settings();
  const blob = await (await fetch(data)).blob();
  const form = new FormData();
  form.append("file", blob, name);
  const r = await fetch(`${server}/v1/quick`, {method: "POST", body: form});
  let out;
  if (r.ok) {
    out = {blob: await r.blob(), edits: Number(r.headers.get("X-Unleak-Edits"))};
  } else {
    const why = await detail(r);
    if (r.status === 422 && why.includes("POST /v1/jobs")) {
      out = await viaJob(server, blob, name);  // audio, video, long scans
    } else {
      return {refused: why, status: r.status};
    }
  }
  if (out.refused) return out;
  const type = out.blob.type || blob.type;
  return {data: await dataUrl(out.blob), type, name: renamed(name, type), edits: out.edits};
}

async function health() {
  const {server} = await settings();
  const r = await fetch(`${server}/healthz`);
  return {ok: r.ok, status: r.status};
}

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  const work = msg.type === "redact" ? redact(msg) : msg.type === "health" ? health() : null;
  if (!work) return false;
  work.then(reply, (e) => reply({error: String((e && e.message) || e)}));
  return true; // the reply comes later
});
