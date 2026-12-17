// Unleak for Outlook: the task pane.
//
// Writing a message: "Redact attachments" sends each attached file to this Unleak server and,
// where anything was removed, swaps the attachment for the redacted copy (the new copy is
// added before the old one is removed, so a failure never loses the attachment).
// Reading a message: each attachment gets a one-time link to a redacted copy.
"use strict";

const $ = (sel) => document.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const JOB_TIMEOUT_MS = 15 * 60 * 1000;
const MAX_BYTES = 25 * 1024 * 1024;
const EXT = {
  "application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/tiff": "tif",
  "video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm", "video/x-matroska": "mkv",
};

function call(fn) {
  return new Promise((resolve, reject) => fn((result) => {
    if (result.status === Office.AsyncResultStatus.Succeeded) resolve(result.value);
    else reject(new Error((result.error && result.error.message) || "Outlook refused"));
  }));
}

function renamed(name, type) {
  // HEIC comes back as PNG: the extension follows the content, the rest of the name stays.
  const want = EXT[type];
  if (!want) return name;
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
  if (ext === want || (want === "jpg" && ext === "jpeg") || (want === "tif" && ext === "tiff")) return name;
  return `${dot > 0 ? name.slice(0, dot) : name}.${want}`;
}

function blobOf(base64, type) {
  const raw = atob(base64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Blob([bytes], {type: type || "application/octet-stream"});
}

function base64Of(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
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

// A job on this server, polled until it is ready. Returns the job.
async function job(blob, name) {
  const form = new FormData();
  form.append("file", blob, name);
  let r = await fetch("/v1/jobs", {method: "POST", body: form});
  if (!r.ok) return {refused: await detail(r), status: r.status};
  let state = await r.json();
  const until = Date.now() + JOB_TIMEOUT_MS;
  let wait = 1000;
  while (!["ready", "failed", "expired", "destroyed"].includes(state.state)) {
    if (Date.now() > until) throw new Error("the Unleak server took too long");
    await sleep(wait);
    wait = Math.min(wait * 1.5, 5000);
    r = await fetch(`/v1/jobs/${state.id}`);
    if (!r.ok) throw new Error(await detail(r));
    state = await r.json();
  }
  if (state.state !== "ready") return {refused: state.error || `the job ${state.state}`, status: 422};
  return state;
}

// The redacted file: quickly for documents and photos, through a job for video, audio and
// long scans.
async function redact(blob, name) {
  const form = new FormData();
  form.append("file", blob, name);
  const r = await fetch("/v1/quick", {method: "POST", body: form});
  if (r.ok) return {blob: await r.blob(), edits: Number(r.headers.get("X-Unleak-Edits"))};
  const why = await detail(r);
  if (!(r.status === 422 && why.includes("POST /v1/jobs"))) return {refused: why, status: r.status};
  const done = await job(blob, name);
  if (done.refused) return done;
  const out = await fetch(done.download);
  if (!out.ok) throw new Error(await detail(out));
  return {blob: await out.blob(), edits: done.summary ? done.summary.edits : null};
}

// ---- the list ------------------------------------------------------------------------------

function row(attachment) {
  const li = document.createElement("li");
  const name = document.createElement("div");
  name.className = "name";
  name.textContent = attachment.name;
  const state = document.createElement("div");
  state.className = "state";
  li.append(name, state);
  $("#files").append(li);
  return {
    li,
    say(text, kind) {
      state.textContent = text;
      li.className = kind || "";
    },
  };
}

function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many}`;
}

function kindOf(attachment) {
  const type = String(attachment.attachmentType).toLowerCase();
  if (type !== "file") return "an attached message or a cloud link, which Unleak does not open";
  if (attachment.isInline) return "a picture in the message itself, which is left as it is";
  if (attachment.size > MAX_BYTES) return "larger than Outlook lets an add-in read";
  return "";
}

function outcome(result) {
  if (result.refused) {
    return result.status === 415
      ? ["Unleak does not read this kind of file. It is unchanged.", "bad"]
      : [`Not redacted: ${result.refused}. It is unchanged.`, "bad"];
  }
  if (result.edits === 0) return ["Nothing to remove was found. It is unchanged.", "ok"];
  const n = result.edits == null ? "Personal data" : plural(result.edits, "item", "items");
  return [`${n} removed.`, "ok"];
}

// ---- writing a message: swap attachments for redacted copies ---------------------------------

async function compose(item) {
  const attachments = await call((cb) => item.getAttachmentsAsync(cb));
  const files = attachments.filter((a) => !kindOf(a));
  $("#intro").textContent = files.length
    ? `Replace ${plural(files.length, "attachment", "attachments")} with copies that have personal data removed.`
    : "This message has no attached files to redact.";
  const rows = new Map();
  for (const a of attachments) {
    const r = row(a);
    const skip = kindOf(a);
    r.say(skip ? `Skipped: ${skip}.` : "Not redacted yet.");
    rows.set(a.id, r);
  }
  if (!files.length) return;
  const go = $("#go");
  go.hidden = false;
  go.addEventListener("click", async () => {
    go.disabled = true;
    let swapped = 0;
    for (const a of files) {
      const r = rows.get(a.id);
      r.say("Redacting…");
      try {
        const content = await call((cb) => item.getAttachmentContentAsync(a.id, cb));
        if (content.format !== "base64") {
          r.say("Skipped: Outlook did not hand over this file's contents.", "bad");
          continue;
        }
        const result = await redact(blobOf(content.content, a.contentType), a.name);
        if (!result.refused && result.edits !== 0) {
          // Add the redacted copy first, then take the original away.
          const data = await base64Of(result.blob);
          const name = renamed(a.name, result.blob.type);
          await call((cb) => item.addFileAttachmentFromBase64Async(data, name, {isInline: false}, cb));
          await call((cb) => item.removeAttachmentAsync(a.id, cb));
          swapped++;
        }
        const [text, kind] = outcome(result);
        r.say(text, kind);
      } catch (e) {
        r.say(`Not redacted: ${e.message || e}. It is unchanged.`, "bad");
      }
    }
    $("#status").textContent = swapped ? "Done. Check the attachments, then send." : "Done.";
    go.disabled = false;
  });
}

// ---- reading a message: one-time links to redacted copies -------------------------------------

function open(url) {
  const ui = Office.context.ui;
  if (ui && typeof ui.openBrowserWindow === "function") ui.openBrowserWindow(url);
  else window.open(url, "_blank", "noopener");
}

async function read(item) {
  const attachments = item.attachments || [];
  const files = attachments.filter((a) => !kindOf(a));
  $("#intro").textContent = files.length
    ? "Get copies of this message's attachments with personal data removed. Each link works once."
    : "This message has no attached files to redact.";
  for (const a of attachments) {
    const r = row(a);
    const skip = kindOf(a);
    if (skip) {
      r.say(`Skipped: ${skip}.`);
      continue;
    }
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Redacted copy";
    r.li.append(button);
    let link = null; // once redacted: the one-time download link
    button.addEventListener("click", async () => {
      button.disabled = true;
      if (link) {
        open(link);
        r.say("Downloaded. The copy is gone from the server.", "ok");
        return;
      }
      r.say("Redacting…");
      try {
        const content = await call((cb) => item.getAttachmentContentAsync(a.id, cb));
        if (content.format !== "base64") throw new Error("Outlook did not hand over this file's contents");
        const done = await job(blobOf(content.content, a.contentType), a.name);
        if (done.refused) {
          r.say(outcome(done)[0].replace(" It is unchanged.", ""), "bad");
          return;
        }
        const edits = done.summary ? done.summary.edits : null;
        r.say(edits === 0 ? "Nothing to remove was found. The copy is ready." : `${outcome({edits})[0]} The copy is ready.`, "ok");
        link = new URL(`${done.download}&name=${encodeURIComponent(a.name)}`, location.origin).href;
        button.textContent = "Download";
        button.disabled = false;
      } catch (e) {
        r.say(`Not redacted: ${e.message || e}.`, "bad");
        button.disabled = false;
      }
    });
  }
}

Office.onReady(() => {
  const item = Office.context.mailbox && Office.context.mailbox.item;
  if (!item) {
    $("#intro").textContent = "Open a message to use Unleak.";
    return;
  }
  const work = typeof item.getAttachmentsAsync === "function" ? compose(item) : read(item);
  work.catch((e) => { $("#status").textContent = `Something went wrong: ${e.message || e}`; });
});
