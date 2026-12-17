// Masked copies from DigiLocker: sign in, list issued documents, download a masked copy.
"use strict";

const $ = (sel) => document.querySelector(sel);
const API = "/v1/integrations/digilocker";
const NOTES = {
  cancelled: "Sign-in was cancelled in DigiLocker.",
  expired: "That sign-in took too long. Please try again.",
  failed: "DigiLocker did not complete the sign-in. Please try again.",
};

function show(id) {
  for (const s of ["#signin", "#docs", "#unavailable"]) $(s).hidden = s !== id;
}

async function detail(r) {
  try {
    const body = await r.json();
    return typeof body.detail === "string" ? body.detail : `HTTP ${r.status}`;
  } catch {
    return `HTTP ${r.status}`;
  }
}

function signIn(note) {
  $("#signin-note").textContent = note || "Unleak only reads the document you pick, when you pick it.";
  show("#signin");
}

async function masked(doc, button) {
  button.disabled = true;
  $("#doc-status").textContent = `Masking ${doc.name}…`;
  try {
    const r = await fetch(`${API}/masked`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({uri: doc.uri, name: doc.name, keep_last_four: $("#keep-four").checked}),
    });
    if (r.status === 401) return signIn("Your DigiLocker sign-in has ended. Please sign in again.");
    if (!r.ok) {
      $("#doc-status").textContent = `Not masked: ${await detail(r)}`;
      return;
    }
    const edits = Number(r.headers.get("X-Unleak-Edits"));
    const name = (/filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "") || [])[1] || "masked.pdf";
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    $("#doc-status").textContent = edits
      ? `${name}: ${edits} item${edits === 1 ? "" : "s"} masked. It is in your downloads.`
      : `${name}: nothing to mask was found. It is in your downloads.`;
  } catch (e) {
    $("#doc-status").textContent = `Not masked: ${e.message || e}`;
  } finally {
    button.disabled = false;
  }
}

async function load() {
  const config = await (await fetch("/v1/config")).json().catch(() => ({}));
  if (!config.digilocker) return show("#unavailable");
  const params = new URLSearchParams(location.search);
  if (params.get("signin")) history.replaceState(null, "", location.pathname);
  const r = await fetch(`${API}/documents`);
  if (r.status === 401) return signIn(NOTES[params.get("signin")]);
  show("#docs");
  if (!r.ok) {
    $("#doc-status").textContent = await detail(r);
    return;
  }
  const {documents} = await r.json();
  const list = $("#doc-list");
  list.replaceChildren();
  if (!documents.length) $("#doc-status").textContent = "Your DigiLocker has no issued documents Unleak can mask.";
  for (const doc of documents) {
    const li = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = doc.issuer ? `${doc.name} (${doc.issuer})` : doc.name;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn btn-ghost";
    button.textContent = "Masked copy";
    button.addEventListener("click", () => masked(doc, button));
    li.append(label, " ", button);
    list.append(li);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("#signout").addEventListener("click", async () => {
    await fetch(`${API}/signout`, {method: "POST"});
    $("#doc-list").replaceChildren();
    signIn("Signed out. Unleak no longer has access to your DigiLocker.");
  });
  load().catch((e) => {
    show("#signin");
    $("#signin-note").textContent = `Something went wrong: ${e.message || e}`;
  });
});
