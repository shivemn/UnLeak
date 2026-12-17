// Unleak for Outlook: the check at Send (Smart Alerts, Mailbox 1.12).
//
// Each file attached to the message is sent to this Unleak server's /v1/verify, which reads it
// and forgets it. If one still shows personal data, Outlook asks whether to send anyway or go
// back (and, on newer Outlook, opens Unleak's pane to redact it). If the server cannot be
// reached, the message is sent: a mail client must not stop working because Unleak is down.
//
// Outlook for Windows runs this file in a bare JavaScript runtime without a page: no DOM, no
// FormData, Blob, atob or TextEncoder. So the request body is built by hand, from bytes.
"use strict";

var UNLEAK = (function () {
  var B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  var MAX_BYTES = 25 * 1024 * 1024; // Outlook's own attachment limit
  var TIMEOUT_MS = 60 * 1000;

  function server() {
    // The Unleak server that served this file writes its address into UNLEAK.origin below;
    // Outlook for Windows runs this file with no page, so there is no location to ask.
    return UNLEAK.origin || (typeof location !== "undefined" ? location.origin : "");
  }

  function bytesOf(base64) {
    var clean = String(base64).replace(/[^A-Za-z0-9+/]/g, "");
    var out = new Uint8Array(Math.floor((clean.length * 3) / 4));
    var n = 0;
    for (var i = 0; i < clean.length; i += 4) {
      var a = B64.indexOf(clean[i]), b = B64.indexOf(clean[i + 1]);
      var c = i + 2 < clean.length ? B64.indexOf(clean[i + 2]) : -1;
      var d = i + 3 < clean.length ? B64.indexOf(clean[i + 3]) : -1;
      out[n++] = (a << 2) | (b >> 4);
      if (c >= 0) out[n++] = ((b & 15) << 4) | (c >> 2);
      if (d >= 0) out[n++] = ((c & 3) << 6) | d;
    }
    return out.subarray(0, n);
  }

  function ascii(text) {
    var out = new Uint8Array(text.length);
    for (var i = 0; i < text.length; i++) out[i] = text.charCodeAt(i) & 0x7f;
    return out;
  }

  function multipart(bytes, name) {
    // The name only helps the server's error messages; keep it to plain ASCII.
    var safe = String(name || "attachment").replace(/[^A-Za-z0-9._ -]/g, "_").slice(0, 100);
    var boundary = "unleak" + Math.random().toString(16).slice(2) + Date.now().toString(16);
    var head = ascii("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" + safe +
      "\"\r\nContent-Type: application/octet-stream\r\n\r\n");
    var tail = ascii("\r\n--" + boundary + "--\r\n");
    var body = new Uint8Array(head.length + bytes.length + tail.length);
    body.set(head, 0);
    body.set(bytes, head.length);
    body.set(tail, head.length + bytes.length);
    return {body: body, type: "multipart/form-data; boundary=" + boundary};
  }

  function call(fn) {
    // Office's callback APIs, as promises.
    return new Promise(function (resolve, reject) {
      fn(function (result) {
        if (result.status === "succeeded" || result.status === Office.AsyncResultStatus.Succeeded) resolve(result.value);
        else reject(result.error || new Error("Outlook refused"));
      });
    });
  }

  function withTimeout(promise, ms) {
    return new Promise(function (resolve, reject) {
      var timer = setTimeout(function () { reject(new Error("timed out")); }, ms);
      promise.then(function (v) { clearTimeout(timer); resolve(v); },
        function (e) { clearTimeout(timer); reject(e); });
    });
  }

  // What /v1/verify found that a person would not want to send: visible personal data, or
  // anything hidden (leaks). Returns a short description, or "" when there is nothing.
  function found(report) {
    var kinds = {};
    var count = 0;
    (report.findings || []).forEach(function (f) {
      if (f.type === "not_checked") return;
      if (f.type === "remaining_pii" || (f.severity !== "info" && f.severity !== "low")) {
        count++;
        kinds[String(f.detail || f.type).replace(/^visible /, "")] = true;
      }
    });
    if (!count) return "";
    return Object.keys(kinds).slice(0, 4).join(", ");
  }

  function check(item, attachment) {
    return call(function (cb) { item.getAttachmentContentAsync(attachment.id, cb); }).then(function (content) {
      if (content.format !== "base64") return "";
      var bytes = bytesOf(content.content);
      if (!bytes.length || bytes.length > MAX_BYTES) return "";
      var form = multipart(bytes, attachment.name);
      return fetch(server() + "/v1/verify", {method: "POST", headers: {"Content-Type": form.type}, body: form.body})
        .then(function (r) {
          if (!r.ok) return ""; // a kind Unleak does not read, or a refusal: nothing to say
          return r.json().then(found);
        });
    });
  }

  function onMessageSend(event) {
    var item = Office.context.mailbox.item;
    var done = false;
    function finish(options) {
      if (done) return;
      done = true;
      event.completed(options);
    }
    call(function (cb) { item.getAttachmentsAsync(cb); }).then(function (attachments) {
      var files = (attachments || []).filter(function (a) {
        var type = String(a.attachmentType).toLowerCase();
        return type === "file" && !a.isInline && a.size <= MAX_BYTES;
      });
      return Promise.all(files.map(function (a) {
        return withTimeout(check(item, a), TIMEOUT_MS).then(function (what) {
          return what ? {name: a.name, what: what} : null;
        }, function () { return null; });
      }));
    }).then(function (results) {
      var hits = results.filter(Boolean);
      if (!hits.length) return finish({allowEvent: true});
      var lines = hits.map(function (h) { return h.name + " (" + h.what + ")"; });
      finish({
        allowEvent: false,
        errorMessage: "Unleak found personal data in " + lines.join("; ") +
          ". Open Unleak to redact it, or send it as it is.",
        cancelLabel: "Redact with Unleak",
        commandId: "unleakComposeButton",
      });
    }).catch(function () {
      finish({allowEvent: true});
    });
  }

  return {onMessageSend: onMessageSend, bytesOf: bytesOf, multipart: multipart, found: found, origin: "{UNLEAK_ORIGIN}"};
})();

function onMessageSend(event) { UNLEAK.onMessageSend(event); }

if (typeof Office !== "undefined" && Office.actions && Office.actions.associate) {
  Office.actions.associate("onMessageSend", onMessageSend);
}
