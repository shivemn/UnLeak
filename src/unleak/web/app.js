"use strict";

// Unleak's web page: talks only to this server's /v1 API, keeps nothing in the browser,
// and never inserts server text as HTML.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

let maxUploadMb = 100;

const ENTITY = {
  aadhaar: "Aadhaar number", aadhaar_vid: "Aadhaar virtual ID", pan: "PAN", ifsc: "IFSC code",
  upi: "UPI ID", gstin: "GSTIN", voter_id: "Voter ID", passport: "Passport number", phone: "Phone number",
  vehicle: "Vehicle number", email: "Email address", card: "Card number", person: "Name",
  address: "Address", organisation: "Organisation", otp: "One-time password", number: "Long number",
  face: "Face", plate: "Number plate", qr_code: "QR code", avatar: "Profile picture",
  signature: "Signature", status_bar: "Phone status bar", custom: "Custom item",
};

const STATE_TEXT = {
  received: "Uploaded. Waiting for a turn…",
  detecting: "Looking for personal data…",
  planned: "Looking for personal data…",
  applying: "Removing it and checking the result…",
};

// ---- small helpers -------------------------------------------------------------------

function show(el, on = true) { el.classList.toggle("hidden", !on); }

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

function where(part) {
  if (!part) return "";
  let m;
  if ((m = part.match(/^page:(\d+)$/))) return `Page ${m[1]}`;
  if ((m = part.match(/^scan:(\d+)/))) return `Page ${m[1]} (scanned)`;
  if ((m = part.match(/^annot:(\d+):/))) return `Comment on page ${m[1]}`;
  if ((m = part.match(/^widget:(\d+):/))) return `Form field on page ${m[1]}`;
  if ((m = part.match(/sheet(\d+)\.xml#c([A-Z]+\d+)/))) return `Sheet ${m[1]}, cell ${m[2]}`;
  if (/sharedStrings|inlineStr|xl\/worksheets/.test(part)) return "In the spreadsheet";
  if ((m = part.match(/slides\/slide(\d+)\.xml/))) return `Slide ${m[1]}`;
  if (/notesSlide/.test(part)) return "Speaker notes";
  if (/header\d*\.xml/.test(part)) return "Header";
  if (/footer\d*\.xml/.test(part)) return "Footer";
  if (/comments/.test(part)) return "Comment";
  if (/footnotes|endnotes/.test(part)) return "Footnote";
  if (/word\/document\.xml/.test(part)) return "In the text";
  if ((m = part.match(/\/media\/([^#@/]+)/))) return `Picture: ${m[1]}`;
  if (part === "image") return "In the picture";
  if (part === "text") return "In the text";
  if (part === "audio") return "In the sound";
  if (part === "video" || part === "frames") return "On screen";
  return part.length > 40 ? part.slice(0, 37) + "…" : part;
}

async function api(path, options = {}) {
  let resp;
  try {
    resp = await fetch(path, { credentials: "omit", cache: "no-store", ...options });
  } catch (e) {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (resp.ok) return resp;
  let detail = "";
  try { detail = (await resp.json()).detail || ""; } catch (e) { /* not JSON */ }
  const messages = {
    413: `That file is too large. The limit is ${maxUploadMb} MB.`,
    415: detail || "Unleak cannot read this kind of file.",
    429: "Too many requests from your connection. Wait a minute and try again.",
    503: detail || "The server is busy. Try again in a minute.",
  };
  const err = new Error(messages[resp.status] || (typeof detail === "string" && detail) || `The server said ${resp.status}.`);
  err.status = resp.status;
  throw err;
}

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// Minor findings of one kind are told once, not once per box.
const MINOR_SUMMARY = {
  length_leak: (n) => `The width of ${n === 1 ? "a black box" : `${n} black boxes`} hints at how long the removed ` +
    `text was. To avoid this, turn on "hide how long each removed value was" in the options.`,
};

function renderReport(list, findings, cleanText) {
  list.replaceChildren();
  const serious = findings.filter((f) => !["info", "low"].includes(f.severity));
  const minor = findings.filter((f) => ["info", "low"].includes(f.severity));
  if (cleanText && serious.length === 0) list.append(el("li", { class: "ok", text: cleanText }));
  for (const f of serious) {
    const li = el("li", { class: "bad" }, el("span", { class: "detail", text: f.detail + (f.preview ? `: ${f.preview}` : "") }));
    const w = where(f.location && f.location.part);
    if (w) li.append(el("span", { class: "where", text: w }));
    list.append(li);
  }
  const byType = new Map();
  for (const f of minor) byType.set(f.type, [...(byType.get(f.type) || []), f]);
  for (const [type, items] of byType) {
    const text = MINOR_SUMMARY[type] ? MINOR_SUMMARY[type](items.length)
      : items[0].detail + (items.length > 1 ? ` (and ${items.length - 1} more like it)` : "");
    list.append(el("li", { class: "low" }, el("span", { class: "detail", text })));
  }
}

function showError(message, findings = []) {
  for (const p of $$("[role=tabpanel] .card")) show(p, false);
  $("#error .error-text").textContent = message;
  renderReport($("#error .report"), findings, "");
  show($("#error"));
}

function resetAll() {
  show($("#error"), false);
  for (const id of ["redact", "check", "shield", "trace"]) {
    const form = $(`#${id}-form`);
    form.reset();
    $$(".drop-name", form).forEach((n) => { n.textContent = ""; });
    show(form);
  }
  for (const id of ["#redact-progress", "#redact-review", "#redact-result", "#check-result",
    "#shield-progress", "#shield-result", "#trace-result"]) show($(id), false);
  current = null;
}

// ---- tabs and drop zones ------------------------------------------------------------------

function selectTab(tab) {
  for (const t of $$("[role=tab]")) {
    const on = t === tab;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    $("#" + t.getAttribute("aria-controls")).hidden = !on;
  }
  show($("#error"), false);
}

function setupTabs() {
  const tabs = $$("[role=tab]");
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      const next = tabs[(i + step + tabs.length) % tabs.length];
      next.focus();
      selectTab(next);
    });
  });
}

function setupDrops() {
  for (const drop of $$(".drop")) {
    const input = $("input[type=file]", drop);
    const name = $(".drop-name", drop);
    const update = () => {
      const files = Array.from(input.files);
      name.textContent = files.map((f) => f.name).join(", ");
    };
    input.addEventListener("change", update);
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("over");
      if (e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        update();
      }
    });
  }
}

function tooBig(file) {
  if (file && file.size > maxUploadMb * 1024 * 1024) {
    showError(`That file is ${(file.size / 1048576).toFixed(0)} MB. The limit is ${maxUploadMb} MB.`);
    return true;
  }
  return false;
}

// ---- jobs ----------------------------------------------------------------------------------

let current = null; // {id, panel, shield}

async function poll(id, onState) {
  let delay = 1000;
  for (;;) {
    if (!current || current.id !== id) return; // cancelled
    let status;
    try {
      status = await (await api(`/v1/jobs/${id}`)).json();
    } catch (e) {
      if (e.status === 404) { showError("This job has expired and its file was deleted. Please upload it again."); return; }
      throw e;
    }
    if (await onState(status)) return;
    await new Promise((r) => setTimeout(r, delay));
    delay = Math.min(delay * 1.4, 5000);
  }
}

async function cancel() {
  if (current) {
    const id = current.id;
    current = null;
    try { await api(`/v1/jobs/${id}`, { method: "DELETE" }); } catch (e) { /* already gone */ }
  }
  resetAll();
}

async function failedJob(status) {
  let findings = [];
  try { findings = (await (await api(`/v1/jobs/${status.id}/report`)).json()).findings || []; } catch (e) { /* none */ }
  const message = status.error && status.error.includes("leaks")
    ? "Unleak could not confirm that everything was removed, so it will not hand the file back. This is what it could still find:"
    : `Unleak could not finish: ${status.error || status.state}.`;
  showError(message, findings);
}

function oneDownload(link, href, panel) {
  link.href = href;
  link.classList.remove("disabled");
  link.setAttribute("download", "");
  link.onclick = () => {
    setTimeout(() => {
      link.classList.add("disabled");
      link.textContent = "Downloaded";
      $(".once", panel) && ($(".once", panel).textContent = "Downloaded. The file has now been deleted from our server.");
    }, 300);
  };
}

// ---- redact --------------------------------------------------------------------------------

async function startRedact(e) {
  e.preventDefault();
  const form = e.currentTarget;
  const file = $("#redact-file").files[0];
  if (!file || tooBig(file)) return;
  const f = new FormData(form);
  const body = new FormData();
  body.append("file", file);
  body.append("mode", f.get("review") ? "review" : "auto");
  for (const name of ["names", "partial_aadhaar", "hide_length", "blur_faces", "drop_audio", "shield"]) {
    body.append(name, f.get(name) ? "true" : "false");
  }
  body.append("shield_strength", f.get("shield_strength"));
  const to = (f.get("trace_to") || "").trim();
  if (to) {
    body.append("trace_to", to);
    body.append("trace_purpose", (f.get("trace_purpose") || "").trim());
  }
  show(form, false);
  const progress = $("#redact-progress");
  $(".status-text", progress).textContent = "Uploading…";
  show($(".slow-note", progress), /^(video|audio)\//.test(file.type));
  show(progress);
  try {
    const job = await (await api("/v1/jobs", { method: "POST", body })).json();
    current = { id: job.id, shield: !!f.get("shield") };
    await poll(job.id, redactState);
  } catch (err) {
    showError(err.message);
  }
}

async function redactState(status) {
  const progress = $("#redact-progress");
  if (status.state in STATE_TEXT) {
    let text = STATE_TEXT[status.state];
    if (status.state === "applying" && current && current.shield) text += " Protecting the photo can take a few minutes.";
    $(".status-text", progress).textContent = text;
    return false;
  }
  if (status.state === "awaiting_review") {
    await showReview(status.id);
    return true;
  }
  if (status.state === "ready") {
    await showResult(status);
    return true;
  }
  if (status.state === "failed") { await failedJob(status); return true; }
  showError("This job has expired and its file was deleted. Please upload it again.");
  return true;
}

async function showReview(id) {
  const data = await (await api(`/v1/jobs/${id}/detections`)).json();
  const review = $("#redact-review");
  const list = $(".findings", review);
  list.replaceChildren();
  for (const d of data.detections) {
    const box = el("input", { type: "checkbox", value: String(d.index) });
    box.checked = true;
    const what = el("span", { class: "what", text: ENTITY[d.entity] || d.entity });
    if (d.preview) what.append(el("span", { class: "preview", text: d.preview }));
    list.append(el("li", {}, el("label", {}, box, what, el("span", { class: "where", text: where(d.part) }))));
  }
  show($(".empty", review), data.detections.length === 0);
  show($(".row-actions", review), data.detections.length > 1);
  $(".apply", review).textContent = data.detections.length ? "Remove ticked items" : "Clean the metadata";
  show($("#redact-progress"), false);
  show(review);
}

async function applyReview() {
  if (!current) return;
  const review = $("#redact-review");
  const keep = $$(".findings input", review).filter((b) => !b.checked).map((b) => Number(b.value));
  show(review, false);
  const progress = $("#redact-progress");
  $(".status-text", progress).textContent = STATE_TEXT.applying;
  show(progress);
  try {
    await api(`/v1/jobs/${current.id}/approve`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ keep }),
    });
    await poll(current.id, redactState);
  } catch (err) {
    showError(err.message);
  }
}

async function showResult(status) {
  const panel = $("#redact-result");
  let findings = [];
  try { findings = (await (await api(`/v1/jobs/${status.id}/report`)).json()).findings || []; } catch (e) { /* none */ }
  const n = (status.summary && status.summary.edits) || 0;
  $(".result-title", panel).textContent = n ? `${n} item${n === 1 ? "" : "s"} removed` : "Cleaned";
  $(".result-title", panel).className = "result-title ok";
  let text = "Unleak checked the result again with a separate reader before giving it back.";
  if (status.shield) text += ` The photo is also protected against AI editing (${status.shield.level || "done"}).`;
  $(".result-text", panel).textContent = text;
  renderReport($(".report", panel), findings, "Nothing that was removed can be read in the file.");
  oneDownload($(".download", panel), status.download, panel);
  const receiptBtn = $(".receipt", panel);
  show(receiptBtn, !!status.receipt);
  show($(".receipt-note", panel), !!status.receipt);
  if (status.receipt) {
    const mark = (status.receipt.signed && status.receipt.signed.mark_id) || "receipt";
    receiptBtn.onclick = () => saveBlob(new Blob([JSON.stringify(status.receipt, null, 2)],
      { type: "application/json" }), `unleak-receipt-${mark}.json`);
  }
  show($("#redact-progress"), false);
  show(panel);
}

// ---- check ----------------------------------------------------------------------------------

async function startCheck(e) {
  e.preventDefault();
  const file = $("#check-file").files[0];
  if (!file || tooBig(file)) return;
  const body = new FormData();
  body.append("file", file);
  const form = e.currentTarget;
  const button = $("button[type=submit]", form);
  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const rep = await (await api("/v1/verify", { method: "POST", body })).json();
    const panel = $("#check-result");
    const title = $(".result-title", panel);
    title.textContent = rep.clean ? "Nothing hidden found" : `${rep.leaks} problem${rep.leaks === 1 ? "" : "s"} found`;
    title.className = "result-title " + (rep.clean ? "ok" : "bad");
    renderReport($(".report", panel), rep.findings || [], "No hidden text, old versions, or readable personal data.");
    show(form, false);
    show(panel);
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "Check it";
  }
}

// ---- shield ---------------------------------------------------------------------------------

async function startShield(e) {
  e.preventDefault();
  const form = e.currentTarget;
  const file = $("#shield-file").files[0];
  if (!file || tooBig(file)) return;
  const f = new FormData(form);
  const body = new FormData();
  body.append("file", file);
  body.append("strength", f.get("strength"));
  body.append("faces_only", f.get("faces_only") ? "true" : "false");
  show(form, false);
  const progress = $("#shield-progress");
  $(".status-text", progress).textContent = "Uploading…";
  show(progress);
  try {
    const job = await (await api("/v1/shield", { method: "POST", body })).json();
    current = { id: job.id, shield: true };
    await poll(job.id, async (status) => {
      if (["received", "detecting", "planned", "applying"].includes(status.state)) {
        $(".status-text", progress).textContent = "Protecting the photo…";
        return false;
      }
      if (status.state === "ready") {
        const panel = $("#shield-result");
        const s = status.shield || {};
        const p = s.protection || {};
        $(".result-text", panel).textContent =
          `Protection: ${s.level || "added"}` + (p.jpeg_75 !== undefined ? ` (it holds up after compression: ${Math.round(p.jpeg_75 * 100)}%)` : "") +
          (s.psnr_db ? `. The change is ${s.psnr_db >= 36 ? "very hard" : s.psnr_db >= 31 ? "hard" : "possible"} to see.` : ".");
        oneDownload($(".download", panel), status.download, panel);
        show(progress, false);
        show(panel);
        return true;
      }
      if (status.state === "failed") { await failedJob(status); return true; }
      showError("This job has expired. Please try again.");
      return true;
    });
  } catch (err) {
    showError(err.message);
  }
}

// ---- trace ----------------------------------------------------------------------------------

async function traceBody() {
  const body = new FormData();
  body.append("file", $("#trace-file").files[0]);
  for (const r of Array.from($("#trace-receipts").files)) body.append("receipt", await r.text());
  return body;
}

async function startTrace(e) {
  e.preventDefault();
  const form = e.currentTarget;
  const file = $("#trace-file").files[0];
  if (!file || tooBig(file)) return;
  const button = $("button[type=submit]", form);
  button.disabled = true;
  button.textContent = "Reading…";
  try {
    const res = await (await api("/v1/trace/decode", { method: "POST", body: await traceBody() })).json();
    const panel = $("#trace-result");
    const title = $(".result-title", panel);
    const text = $(".result-text", panel);
    if (!res.found) {
      title.textContent = "No Unleak mark found";
      title.className = "result-title";
      text.textContent = "This copy carries no mark this server can read. It may not have been marked, or it was changed too much (heavily cropped, rotated at an angle, or photographed from a screen).";
    } else {
      title.className = "result-title ok";
      const r = res.receipt;
      if (r && r.matched) {
        const label = r.label || {};
        title.textContent = label.recipient ? `This is the copy you gave to ${label.recipient}` : "This copy matches one of your receipts";
        text.textContent = (label.purpose ? `Purpose: ${label.purpose}. ` : "") +
          `Shared ${r.issued_at ? new Date(r.issued_at).toLocaleString() : ""}. ` +
          (r.signature_valid ? "The receipt's signature is valid." : "Warning: the receipt's signature does not check out.");
      } else {
        title.textContent = `Unleak mark found: ${res.mark_id}`;
        text.textContent = (res.authenticated ? "It was made by this server. " : "It was found only in the public layer, so it is not proof on its own. ") +
          (r ? "None of the receipts you gave match it." : "Add your receipts to see whose copy it is.");
      }
    }
    show($(".evidence", panel), !!res.found);
    show(form, false);
    show(panel);
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.textContent = "Read the mark";
  }
}

async function evidence(e) {
  e.preventDefault();
  const form = e.currentTarget; // gone once the handler awaits anything
  const f = new FormData(form);
  const body = await traceBody();
  for (const name of ["platform", "content_url", "complainant", "contact"]) {
    const v = (f.get(name) || "").trim();
    if (v) body.append(name, v);
  }
  body.append("intimate", f.get("intimate") ? "true" : "false");
  const button = $("button[type=submit]", form);
  button.disabled = true;
  try {
    const blob = await (await api("/v1/trace/evidence", { method: "POST", body })).blob();
    saveBlob(blob, "unleak-evidence.pdf");
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
  }
}

// ---- start -----------------------------------------------------------------------------------

async function loadConfig() {
  try {
    const cfg = await (await api("/v1/config")).json();
    maxUploadMb = cfg.max_upload_mb || maxUploadMb;
  } catch (e) { /* keep the default */ }
  $$(".max-mb").forEach((n) => { n.textContent = String(maxUploadMb); });
}

// ---- shared from the phone's share sheet ------------------------------------------------------
// Installed Unleak appears in the share sheet; sw.js holds the shared file on the device and sends
// the page here with ?shared=1. Put it in the Redact box, so pressing Redact is still the person's.

async function pickUpShared() {
  const shared = new URLSearchParams(location.search).get("shared");
  if (!shared) return;
  history.replaceState(null, "", "/");
  if (shared === "unsupported") {
    showError("Unleak got the shared file before it was ready on this phone, so it was not kept. Open Unleak once, then share the file again.");
    return;
  }
  if (shared !== "1" || !("caches" in window)) {
    if (shared === "none") showError("Nothing that Unleak can read was shared. Share a file, such as a PDF or a photo.");
    return;
  }
  const box = await caches.open("unleak-share");
  const held = await box.match("/shared-file");
  await box.delete("/shared-file");
  if (!held) return;
  const name = decodeURIComponent(held.headers.get("X-Name") || "shared-file");
  const blob = await held.blob();
  const file = new File([blob], name, { type: blob.type });
  const input = $("#redact-file");
  const list = new DataTransfer();
  list.items.add(file);
  input.files = list.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
  selectTab($("#tab-redact"));
  $("#tool")?.scrollIntoView();
  if (Number(held.headers.get("X-More") || 0) > 0) {
    showError(`Only ${name} was taken. Unleak redacts one file at a time: share the others one by one.`);
  } else {
    tooBig(file);
  }
}

function registerWorker() {
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => { /* sharing just won't offer Unleak */ });
}

// Anything unexpected: say so plainly instead of leaving a spinner turning.
window.addEventListener("unhandledrejection", (e) => {
  console.error(e.reason);
  showError("Something unexpected went wrong on this page. Please reload it and try again.");
});

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupDrops();
  loadConfig();
  $("#redact-form").addEventListener("submit", startRedact);
  $("#check-form").addEventListener("submit", startCheck);
  $("#shield-form").addEventListener("submit", startShield);
  $("#trace-form").addEventListener("submit", startTrace);
  $("#evidence-form").addEventListener("submit", evidence);
  $("#redact-review .apply").addEventListener("click", applyReview);
  $(".select-all").addEventListener("click", () => $$("#redact-review .findings input").forEach((b) => { b.checked = true; }));
  $(".select-none").addEventListener("click", () => $$("#redact-review .findings input").forEach((b) => { b.checked = false; }));
  // Links that open a tab (in the header and the hero), and the header's glass once scrolled.
  $$("a[data-tab]").forEach((a) => a.addEventListener("click", () => {
    const tab = document.getElementById(a.dataset.tab);
    if (tab) selectTab(tab);
  }));
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 24);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  $$(".cancel").forEach((b) => b.addEventListener("click", cancel));
  $$(".restart").forEach((b) => b.addEventListener("click", resetAll));
  registerWorker();
  pickUpShared();
});
