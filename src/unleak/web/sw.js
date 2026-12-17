// Unleak's service worker. It does one thing: when Unleak is installed and a file is shared to it
// from the phone's share sheet, the browser POSTs that file to /share. The file is held here, on the
// device, for the page to pick up, and never sent to the server until the person presses Redact.
// Nothing else is cached or intercepted.
"use strict";

const BOX = "unleak-share";
const KEY = "/shared-file";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "POST" || url.origin !== location.origin || url.pathname !== "/share") return;
  event.respondWith(take(event.request));
});

async function take(request) {
  let files = [];
  try {
    files = (await request.formData()).getAll("file").filter((f) => f instanceof File && f.size > 0);
  } catch (e) { /* nothing usable was shared */ }
  const box = await caches.open(BOX);
  await box.delete(KEY);
  if (!files.length) return Response.redirect("/?shared=none", 303);
  const file = files[0];
  await box.put(KEY, new Response(file, {
    headers: {
      "Content-Type": file.type || "application/octet-stream",
      "X-Name": encodeURIComponent(file.name || "shared-file"),
      "X-More": String(files.length - 1),
    },
  }));
  return Response.redirect("/?shared=1", 303);
}
