const DEFAULTS = {server: "http://localhost:8000", onError: "ask", allSites: false};
const $ = (id) => document.getElementById(id);
const say = (text) => ($("status").textContent = text);

function origin(url) {
  const u = new URL(url);
  return `${u.protocol}//${u.hostname}/*`;
}

async function load() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  $("server").value = s.server;
  $("onError").value = s.onError;
  $("allSites").checked = s.allSites;
}

$("save").addEventListener("click", async () => {
  let server = $("server").value.trim().replace(/\/+$/, "");
  try {
    new URL(server);
  } catch {
    say("That is not a web address.");
    return;
  }
  const allSites = $("allSites").checked;
  // Permissions are asked for in the click: the server's address, and every site if wanted.
  const origins = [origin(server), ...(allSites ? ["https://*/*", "http://*/*"] : [])];
  const granted = await chrome.permissions.request({origins});
  if (!granted) {
    say("Unleak needs permission to reach your server" + (allSites ? " and the sites you visit." : "."));
    return;
  }
  await chrome.storage.sync.set({server, onError: $("onError").value, allSites});
  say("Saved.");
});

$("test").addEventListener("click", async () => {
  say("Checking…");
  try {
    const r = await chrome.runtime.sendMessage({type: "health"});
    say(r && r.ok ? "Your Unleak server answered." : `No answer from the server (${r && (r.error || r.status)}).`);
  } catch (e) {
    say(`No answer from the server (${e.message || e}).`);
  }
});

load();
