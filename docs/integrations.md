# Integrations

Ways to use Unleak where files are already shared. Each talks to an Unleak server
you run (see [deploy.md](deploy.md)); none sends a file anywhere else.

## Browser extension: redact before you upload

`integrations/browser/` is an extension for Chrome, Edge, Brave and other Chromium
browsers. When you pick, drop or paste a file into an AI chat (ChatGPT, Claude,
Gemini, Copilot, Perplexity, DeepSeek, Poe, Grok, Mistral, Meta AI), it catches the
file before the page sees it, has your Unleak server redact it, and gives the page the
redacted copy instead. A notice says what was removed ("Removed 7 items from
statement.pdf").

- **Every website**, if you tick the box in its settings: loan portals, KYC uploads,
  job sites. The browser asks for permission first.
- **Your server only.** The extension's background worker sends the file to the server
  you set (default `http://localhost:8000`); the page itself never talks to it.
  Audio, video and long scans go through the jobs API and are waited for.
- **If a file cannot be cleaned** (the server is down, the file is damaged): ask, cancel
  the upload, or upload the original and say so, as you choose. A format Unleak does
  not read (a ZIP file) is passed on unchanged, with a note.

Install it: open `chrome://extensions`, turn on Developer mode, **Load unpacked**, and
pick the `integrations/browser` folder. Then open its settings (the toolbar icon), set
your server's address, and **Test the connection**. To publish it to the Chrome Web
Store, zip the folder (`cd integrations/browser && zip -r ../unleak-extension.zip .`).

Limits: a site that reads files through the File System Access API
(`showOpenFilePicker`) rather than a file input, a drop or a paste is not covered, and
a file over the server's upload limit (`UNLEAK_MAX_UPLOAD_MB`) is refused.
`tests/test_browser_extension.py` loads the extension into Chromium and checks a picked
and a dropped file, and that an upload is stopped, not leaked, when the server is down.

## WhatsApp: forward a file, get it back redacted

Send or forward a document or a photo to your Unleak number on WhatsApp, and the
redacted copy comes back as a reply to it, with a line saying what was removed. A text
message gets a short explanation; a file Unleak cannot read gets a plain refusal, and
nothing is sent back unchecked.

- **Meta's WhatsApp Cloud API.** Meta posts each message to
  `/v1/integrations/whatsapp/webhook`, signed with your app's secret; a delivery without
  a valid signature is refused before anything is read. The answer to Meta is immediate,
  and the file is cleaned afterwards as an ordinary job (in the worker's sandbox).
- **Photos come back as documents**, so WhatsApp does not recompress them.
- **Nothing is kept.** The job and its files are deleted as soon as the reply is sent;
  phone numbers never reach the logs (only a hash does). WhatsApp delivers some messages
  twice; each is answered once.

Set it up:
1. In [Meta for Developers](https://developers.facebook.com/), create a Business app with
   WhatsApp, add a phone number, and create a permanent system-user token with
   `whatsapp_business_messaging`.
2. Set `UNLEAK_WHATSAPP_TOKEN`, `UNLEAK_WHATSAPP_PHONE_ID` (the number's ID),
   `UNLEAK_WHATSAPP_APP_SECRET` (the app's secret) and `UNLEAK_WHATSAPP_VERIFY_TOKEN`
   (any string), and restart Unleak. Without all four there is no webhook.
3. In the app's WhatsApp configuration, set the callback URL to
   `https://<your server>/v1/integrations/whatsapp/webhook`, the verify token to the same
   string, and subscribe to `messages`.

Meta charges per conversation beyond its free allowance, and files sent over WhatsApp
pass through Meta, as they already do when shared there. `tests/test_whatsapp.py`
simulates the Graph API: signature check, handshake, a document and a photo answered
redacted, duplicates, text, and an unreadable file.

## Share to Unleak from a phone

Unleak's page can be installed as an app ("Install app" or "Add to Home screen" in the
browser's menu). Once installed, **Unleak appears in the phone's share sheet**: share a
PDF, photo, video or recording from any app and Unleak opens with the file already in
the Redact box. Pressing Redact is still yours to do.

- **The file stays on the phone until you press Redact.** The share sheet hands the file
  to Unleak's service worker (`web/sw.js`), which holds it on the device for the page to
  pick up once and then deletes it. The worker caches nothing else and intercepts no
  other request.
- **One file at a time.** If several are shared, the first is taken and the page says so.
- **Where it works:** Chrome, Edge and Samsung Internet on Android, and installed Chrome
  or Edge apps on ChromeOS and Windows. iPhones and iPads can install Unleak to the Home
  Screen, but Safari does not let web apps receive shared files; use the page's file
  picker there.
- **HTTPS is required**, as for any installable app (`localhost` is allowed for testing).
  The deployment in [deploy.md](deploy.md) already serves over HTTPS.
- **If a file is shared before the worker has started** (for example, right after
  installing), the server takes nothing: `POST /share` answers with a redirect to the page,
  which asks you to open Unleak once and share again.

`tests/test_web.py` checks the manifest and icons, the server's fallback, and, in a real
browser, that a shared file lands in the Redact box without being sent to the server.
