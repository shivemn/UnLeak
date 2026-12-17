// Unleak browser extension: catches a file as the user picks, drops or pastes it, before the
// page sees it; has it redacted by the user's own Unleak server (through the background
// worker); and hands the page the redacted copy instead.
(() => {
  if (window.__unleakGuard) return;
  window.__unleakGuard = true;

  const DEFAULTS = {onError: "ask"};
  const delivered = new WeakSet(); // files Unleak handed to the page, or the user let through
  const busy = new WeakSet(); // file inputs whose pick is being cleaned

  const fresh = (list) => Array.from(list || []).filter((f) => !delivered.has(f));

  // ---- a small notice, in a shadow root so the page's styles cannot reach it -------------
  let box = null;
  function notice(text, buttons = []) {
    if (!box) {
      const host = document.createElement("unleak-notice");
      const root = host.attachShadow({mode: "closed"});
      root.innerHTML = `<style>
        div{position:fixed;right:16px;bottom:16px;z-index:2147483647;max-width:360px;padding:12px 14px;
            border-radius:10px;background:#111113;color:#f6f3f0;font:13px/1.45 system-ui,sans-serif;
            box-shadow:0 6px 24px rgba(0,0,0,.35)}
        b{color:#fff}button{margin:8px 8px 0 0;padding:5px 10px;border-radius:6px;border:1px solid #555;
            background:#222;color:#f6f3f0;font:inherit;cursor:pointer}button.go{background:#175fff;border-color:#175fff}
      </style><div role="status" aria-live="polite"></div>`;
      (document.body || document.documentElement).appendChild(host);
      box = root.querySelector("div");
      box.hidden = true;
    }
    box.hidden = false;
    box.textContent = "";
    const p = document.createElement("div");
    p.style.cssText = "all:unset;display:block";
    p.textContent = text;
    box.appendChild(p);
    return new Promise((resolve) => {
      for (const [label, value, cls] of buttons) {
        const b = document.createElement("button");
        b.textContent = label;
        if (cls) b.className = cls;
        b.addEventListener("click", () => resolve(value));
        box.appendChild(b);
      }
      if (!buttons.length) {
        clearTimeout(box._t);
        box._t = setTimeout(() => (box.hidden = true), 6000);
        resolve(null);
      }
    });
  }

  function read(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(r.error);
      r.readAsDataURL(file);
    });
  }

  async function setting(name) {
    try {
      return (await chrome.storage.sync.get(DEFAULTS))[name];
    } catch {
      return DEFAULTS[name];
    }
  }

  // ---- clean a set of files ------------------------------------------------------------------
  // Resolves to the files to hand over, or null to hand over nothing.
  async function clean(files) {
    const out = [];
    const lines = [];
    notice(`Unleak is checking ${files.length === 1 ? files[0].name : `${files.length} files`}…`, []);
    for (const file of files) {
      let res;
      try {
        res = await chrome.runtime.sendMessage({type: "redact", name: file.name, data: await read(file)});
      } catch (e) {
        res = {error: String((e && e.message) || e)};
      }
      if (res && res.data) {
        const blob = await (await fetch(res.data)).blob();
        const copy = new File([blob], res.name, {type: res.type || file.type, lastModified: Date.now()});
        delivered.add(copy);
        out.push(copy);
        lines.push(res.edits ? `Removed ${res.edits} item${res.edits === 1 ? "" : "s"} from ${file.name}.`
                             : `Nothing to remove in ${file.name}.`);
        continue;
      }
      if (res && res.refused && res.status === 415) { // a format Unleak does not read
        delivered.add(file);
        out.push(file);
        lines.push(`${file.name}: not a format Unleak reads, left as it is.`);
        continue;
      }
      const why = res ? res.refused || res.error : "no answer";
      const policy = await setting("onError");
      let choice = policy === "allow" ? "send" : policy === "block" ? "stop" : null;
      if (!choice) {
        choice = await notice(`Unleak could not clean ${file.name}: ${why}`,
                              [["Upload the original", "send"], ["Cancel the upload", "stop", "go"]]);
      }
      if (choice === "stop") {
        notice(`Upload cancelled: ${file.name} was not cleaned.`);
        return null;
      }
      delivered.add(file);
      out.push(file);
      lines.push(`${file.name} uploaded as it was (not cleaned).`);
    }
    notice(lines.join(" "));
    return out;
  }

  // ---- picked with a file input ------------------------------------------------------------
  function onPick(e) {
    const input = e.target;
    if (!e.isTrusted || !(input instanceof HTMLInputElement) || input.type !== "file") return;
    if (busy.has(input)) { // the change after the input event of the same pick
      e.stopImmediatePropagation();
      return;
    }
    const files = fresh(input.files);
    if (!files.length) return;
    e.stopImmediatePropagation();
    busy.add(input);
    clean(files).then((out) => {
      busy.delete(input);
      if (!out) {
        input.value = "";
        return;
      }
      const dt = new DataTransfer();
      out.forEach((f) => dt.items.add(f));
      input.files = dt.files;
      input.dispatchEvent(new Event("input", {bubbles: true, composed: true}));
      input.dispatchEvent(new Event("change", {bubbles: true}));
    });
  }
  window.addEventListener("input", onPick, true);
  window.addEventListener("change", onPick, true);

  // ---- dropped or pasted ---------------------------------------------------------------------
  function onTransfer(e, carrier, remake) {
    if (!e.isTrusted || !carrier) return;
    const files = fresh(carrier.files);
    if (!files.length) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    const target = e.target;
    clean(files).then((out) => {
      if (!out || !out.length) return;
      const dt = new DataTransfer();
      out.forEach((f) => dt.items.add(f));
      target.dispatchEvent(remake(dt));
    });
  }
  window.addEventListener("drop", (e) => onTransfer(e, e.dataTransfer, (dt) => new DragEvent("drop", {
    dataTransfer: dt, bubbles: true, cancelable: true, composed: true, clientX: e.clientX, clientY: e.clientY,
  })), true);
  window.addEventListener("paste", (e) => onTransfer(e, e.clipboardData, (dt) => new ClipboardEvent("paste", {
    clipboardData: dt, bubbles: true, cancelable: true, composed: true,
  })), true);
})();
