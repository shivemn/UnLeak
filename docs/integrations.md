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
