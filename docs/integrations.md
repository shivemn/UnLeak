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

## Outlook: redact attachments before sending, and a check at Send

The Outlook add-in is served by your Unleak server, so there is nothing to build or host
separately. It works in Outlook on the web, new Outlook for Windows, classic Outlook for
Windows and Outlook for Mac (Microsoft 365 or Outlook 2021 and later).

- **While writing a message:** *Unleak → Redact attachments* sends each attached file to
  your server and swaps it for the redacted copy, under the same name. The copy is added
  before the original is removed, so a failure never loses an attachment. A file in which
  nothing was found, or that Unleak does not read, is left as it is, and the pane says so.
  Pictures placed inside the message text, attached emails and cloud links are not changed.
- **At Send (Smart Alerts):** each attached file is checked with `/v1/verify`. If one
  still shows personal data, Outlook asks whether to send it anyway or go back, with a
  button that opens Unleak's pane. If your Unleak server cannot be reached, the message is
  sent: email keeps working when Unleak is down.
- **While reading a message:** *Unleak → Redacted copies* gives a one-time download link
  for a redacted copy of each attachment, named `<original>-redacted.<ext>`.

**Install for yourself:** in Outlook, *Get Add-ins → My add-ins → Add a custom add-in →
Add from URL*, and enter `https://<your Unleak server>/addins/outlook/manifest.xml`.
**For an organisation:** in the Microsoft 365 admin center, *Settings → Integrated apps →
Upload custom apps*, with the same URL. Deploy it this way to be sure of the check at
Send: classic Outlook for Windows runs Send checks only for add-ins an administrator
deployed. Installed by one person, the pane always works.

Set `UNLEAK_PUBLIC_URL` to the address people use (for example
`https://unleak.example.org`). Without it, the manifest uses the address it was
downloaded from. The add-in's pages, under `/addins/`, may be framed by Outlook's domains
and load Office.js from Microsoft; the rest of the site keeps its strict policy.
`/v1/verify` answers any origin, because Outlook for Windows runs the check at Send
outside any page. It returns masked previews only.

`tests/test_outlook_addin.py` runs the real task pane in Chromium against a stand-in for
Office.js: it swaps a PDF's attachment for a redacted copy, leaves a clean file and an
unreadable one alone, and downloads a copy while reading a message. The check at Send runs
in Node with only `fetch` and timers, as Outlook for Windows runs it. The tests cover a
message held for personal data, a clean message, and a message sent while the server is down.

## Gmail: redacted copies of an email's attachments

A Google Workspace add-on (`integrations/gmail/`) in Gmail's side panel, on the web and in
the Gmail apps. Open an email, press *Redact attachments*, and each attachment gets a
one-time link to its redacted copy. Files the server is still working on (long videos)
show *Still working…* with a *Check again* button.

Gmail add-ons cannot change the attachments of a draft, so this covers email you have
received or sent. For the moment of sending in Gmail, use the browser extension with
*Every website* turned on: it redacts files picked or dropped into a page, Gmail's
compose window included.

The add-in asks Google only for the open email (`gmail.addons.current.message.readonly`)
and for outbound requests. It never reads the rest of the mailbox or writes to Drive. It
runs on Google's servers, so **your Unleak server must be reachable from the internet** over
HTTPS.

Set up, with [clasp](https://github.com/google/clasp) or the Apps Script editor:

1. Create an Apps Script project and copy in `Code.gs` and `appsscript.json` (in the
   editor: *Project settings → Show "appsscript.json"*).
2. In `appsscript.json`, replace `https://unleak.example.org/` with your server's address
   in `urlFetchWhitelist` and `logoUrl`.
3. *Project settings → Script properties*: add `UNLEAK_SERVER` with the same address.
4. *Deploy → Test deployments → Install* to use it yourself. For your organisation,
   publish it privately to your Workspace from the Google Cloud console (*Google Workspace
   Marketplace SDK*). An add-on published only inside your own Workspace needs no review
   by Google.

`tests/test_gmail_addon.py` runs `Code.gs` in Node against a real Unleak server, with
stand-ins for Gmail and the card builder. It covers a PDF redacted and downloaded once, a
clean file, an unreadable one, inline pictures left out, the *Check again* path, and an
unreachable server.

## DigiLocker: masked copies of your documents

People sign in with DigiLocker on `/digilocker.html`, pick one of their issued documents
(Aadhaar, PAN, driving licence, marksheets and others DigiLocker issues as PDFs or pictures),
and download a copy with personal data removed. For Aadhaar, the last four digits can stay,
as on UIDAI's own masked Aadhaar. The QR code is covered, so it cannot be scanned for the
details either.

- **Nothing is stored.** The sign-in uses OAuth 2.0 with PKCE. DigiLocker's access token is
  kept only in an encrypted, HTTP-only cookie that lasts at most 15 minutes and is sent
  only to `/v1/integrations/digilocker/`. Each document is fetched when it is picked,
  redacted in a job, handed back, and deleted.
- **A masked copy is for sharing.** It no longer carries the issuer's digital signature;
  anyone who must verify the original does so in DigiLocker.
- Masking counts against the same rate limit as an upload. Only JSON requests can ask for a
  copy, so another site cannot use a signed-in visitor's cookie.

**Going live needs DigiLocker's approval.** Register as a Requester partner (DigiLocker's
partner programme, through API Setu). You get a client ID and secret for the "DigiLocker
Authorized Partner API". Register the callback
`https://<your Unleak server>/v1/integrations/digilocker/callback` as the redirect URI and set:

```bash
UNLEAK_DIGILOCKER_CLIENT_ID=...
UNLEAK_DIGILOCKER_CLIENT_SECRET=...
UNLEAK_DIGILOCKER_REDIRECT_URI=https://unleak.example.org/v1/integrations/digilocker/callback
# Only if DigiLocker gives you other endpoints or scopes:
# UNLEAK_DIGILOCKER_BASE=https://digilocker.meripehchaan.gov.in/public
# UNLEAK_DIGILOCKER_SCOPE=
```

Unleak calls `{base}/oauth2/1/authorize`, `{base}/oauth2/1/token`,
`{base}/oauth2/2/files/issued` and `{base}/oauth2/1/file/{uri}`. Check them against the
specification you receive on approval. Until the settings are given, the routes do not
exist and the page says DigiLocker is not set up.

`tests/test_digilocker.py` runs against a stand-in for DigiLocker that checks the PKCE
verifier, client secret, redirect URI and bearer token. It masks a synthetic Aadhaar with
and without the last four digits, and refuses forged cookies, sign-ins finished in another
browser, and form posts. It also runs the whole sign-in and download in Chromium.

## StopNCII: when an intimate image or video is out

[StopNCII.org](https://stopncii.org) lets an adult stop an intimate image from spreading
on its partner platforms. The person's own device makes a fingerprint (hash) of the image,
and only the fingerprint is shared. StopNCII has no API for others to submit to, by
design, so Unleak does not submit anything. It tells people what to do, and which copy to
use:

- **Photos** are matched by how they look (PDQ). A case made from the original also
  catches the copies sent to others and recompressed reposts. Copies marked by Trace or
  protected by Shield still match. Each Trace mark is random, so the change varies: over
  640 marked copies of four test photos, also after JPEG recompression, it was 0 to 2 bits
  of the 256-bit fingerprint, and once 4 on a CI runner with another numpy. Platforms count
  up to 31 as the same photo. The guidance says "under 8", and `tests/test_stopncii.py`
  holds Trace to that on every run (with `pdqhash`).
- **Videos** are matched only as exact files (MD5), so the case must be made from the very
  copy that is circulating.
- Anyone who was under 18 in the image is sent to Take It Down (NCMEC). Every version of
  the guidance gives India's cybercrime helpline (1930) and emergency number (112).

Where it appears:

- **Trace's evidence report.** When *It is an intimate image* is ticked, the report opens
  with "First: stop it spreading", before the technical detail, with the advice for that
  kind of file. Otherwise the guidance stays in an appendix.
- **`GET /v1/trace/stopncii?kind=image|video`** returns the steps, a plain-text version and
  the links, for pages, bots and apps.
- **The WhatsApp bot.** A message that mentions a leak, nudes, a morphed picture,
  sextortion and the like gets the guidance in reply. The reply says the person need not
  send the image to anyone, the bot included.

## AI assistants (MCP): redact and check files from Claude, Cursor and others

`unleak mcp` runs Unleak as a [Model Context Protocol](https://modelcontextprotocol.io)
server, so an AI assistant on your computer can redact and check your files:

| Tool | What it does |
|---|---|
| `redact_file` | Removes personal data, verifies the result, and saves `FILE.redacted.EXT` beside the original (never over it). |
| `check_file` | Says what a file gives away, visible or hidden (text under boxes, old revisions, metadata...), without changing it. |
| `redact_text` | Cleans text before it is pasted, posted or sent. |
| `find_personal_data` | Lists the files in a folder that hold personal data (videos and audio only if asked). |

**What the assistant sees is masked.** It gets the type, where it was found, and a preview such
as `••••••••••0124`, never the value itself. An assistant's context is one of the places
personal data should not go.

**Only the folders you allow.** Files are read and written only inside the folders given
with `--allow`, after following links, so a link cannot lead out. Without `--allow`, the
folder `unleak mcp` starts in is the only one allowed.

```bash
pip install 'unleak[mcp]'
```

Claude Desktop (*Settings → Developer → Edit Config*, `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "unleak": {
      "command": "unleak",
      "args": ["mcp", "--allow", "/Users/you/Documents", "--allow", "/Users/you/Downloads"]
    }
  }
}
```

Claude Code: `claude mcp add unleak -- unleak mcp --allow ~/Documents`. Cursor, Windsurf and
other MCP clients take the same command and arguments.

**With your Unleak server:** add `--server https://unleak.example.org` to send the work to
your server instead of doing it on the computer. It is lighter on a laptop and uses the
server's models. Answers look the same.

Works with MCP Python SDK 1.9 and later, including 2.x. `tests/test_mcp.py` covers each
tool, values never appearing in answers, refusals outside the allowed folders (paths,
`..` and links), refusals to overwrite, the server mode against a real Unleak server, and
`unleak mcp` started over stdio as an assistant starts it.

## Automation: n8n, Zapier and Make

Each connects to your own Unleak server and offers the same three actions: **Redact a
file**, **Check a file** (what it gives away, with values masked) and **Redact text**. If
your server sits behind a gateway that asks for a token, each connection takes one and
sends it as `Authorization: Bearer <token>`.

### n8n

A community node package, `integrations/n8n` (`n8n-nodes-unleak`). Build it with
`npm ci && npm run build`, then install it in n8n: *Settings → Community Nodes → Install*
once it is published to npm, or for a self-hosted n8n, `npm install` the folder into
`~/.n8n/custom`. Create an *Unleak API* credential with your server's address.

- *Redact File* reads a binary field (`data` by default) and puts the redacted copy in the
  output field, as `NAME.redacted.EXT`, beside the original. Video, audio, long scans and
  *Find Names and Addresses* go through a job, polled until ready, with no time limit.
- *Check File* returns `clean`, `hiddenLeaks`, `visiblePersonalData` and the masked
  findings, and passes the file through.
- The node can also be used as a tool by n8n's AI agents.

`tests/test_n8n_node.py` runs the compiled node against a real Unleak server, through a
stand-in for n8n's execution context. It covers each operation, the job path, the bearer
token, and refusals with and without *Continue On Fail*.

### Zapier

A Zapier Platform app, `integrations/zapier`. To use it in your Zapier account:
`npm install -g zapier-platform-cli`, `zapier login`, `zapier register "Unleak"` and
`zapier push` from that folder. It is then a private app you can invite your team to.

- *Redact File* takes a file (Zapier passes files as links), and returns the redacted
  file, the number of items removed, and what remains.
- **Zapier gives an action about 30 seconds.** Documents and photos fit easily. A long
  video or recording may not: the action then fails with a plain message and cancels the
  job on your server. Use n8n, Make or the API for those.

`tests/test_zapier_app.py` runs the app through `zapier-platform-core`, the code Zapier
itself runs, against a real Unleak server. Stand-ins replace Zapier's file storage and the
call that hands out an upload slot. It also checks the app against Zapier's schema, as
`zapier validate` does.

### Make

A custom app, `integrations/make`, in the parts Make's app editor asks for (*Make → Custom
apps → Create a new app*): `base.json` goes in *Base*, `connection/` in the connection's
*Communication* and *Parameters*, and each folder in `modules/` in that module's
*Communication*, *Mappable parameters* and *Interface*. Its module types are in
`app.json`.

- Its modules make one request each, so *Redact a file* takes documents and photos. For
  video, audio and long scans, use Make's *HTTP → Make a request* module: `POST /v1/jobs`
  with the file, a *Repeater* with *Sleep* polling `GET /v1/jobs/{id}` until `state` is
  `ready`, then *Get a file* from the `download` link.
- Make's own engine cannot run outside Make, so this app is **not tested end to end**.
  `tests/test_make_app.py` checks that every module is complete, uses only the parameters
  it declares, and calls endpoints and form fields the Unleak server really has. Check it
  in Make's editor before relying on it.

## Before files are committed: pre-commit hook and GitHub Action

Personal data ends up in repositories through sample documents, test fixtures, exported
spreadsheets and screenshots. `unleak scan` checks many files at once, and so do the hook
and the Action built on it. They find personal data anyone can see (Aadhaar, PAN, phone
numbers, emails...) and what is hidden in a file: text under a black box, an old revision,
metadata, comments. Values are always masked. Exit code 1 means something was found; 2 means
a file Unleak should read could not be read, which fails the check rather than passing it.

```bash
unleak scan                          # the current folder
unleak scan docs/ --include documents --format sarif -o unleak.sarif
unleak scan --hidden-only            # only what is hidden, for repositories of deliberate sample data
unleak scan --types aadhaar,pan      # only these kinds of visible data
```

`--include documents` checks PDFs, Office files, text, CSV, email and pictures, and leaves
source code alone, where any ten-digit number can look like a phone number. A
`.unleakignore` file (globs, one per line, like `.gitignore`) lists files that are meant to
be there.

**pre-commit** (`.pre-commit-config.yaml`):

```yaml
repos:
  - repo: https://github.com/shivemn/UnLeak
    rev: v0.1.0            # a tag or commit of this repository
    hooks:
      - id: unleak          # visible personal data and hidden leaks
      # - id: unleak-hidden # or only what is hidden
```

The hooks check document, spreadsheet, email and picture files only.

**GitHub Action** (`.github/workflows/unleak.yml`):

```yaml
on: [pull_request]
permissions:
  contents: read
  pull-requests: read
jobs:
  unleak:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: shivemn/UnLeak@v0.1.0
        id: unleak
      # Optional: findings in the Security tab (needs security-events: write).
      # - uses: github/codeql-action/upload-sarif@v4
      #   if: always()
      #   with:
      #     sarif_file: unleak.sarif
```

On a pull request it checks only the files the pull request adds or changes, which it reads
from GitHub's API, so no git history is needed. On other events it checks the whole
repository. Findings appear as annotations on the pull request's files and in the job
summary. Inputs: `paths`, `include`, `ignore`, `types`, `hidden-only`, `media`, `fail` and
`sarif`; outputs: `found` and `checked`.

`tests/test_scan.py` covers the command (exit codes, ignore files, type filters, SARIF
with line numbers, values never shown), the hooks' file patterns, and the Action's logic
against a stand-in GitHub API (only a pull request's files, annotations, summary, outputs).

## Python SDK

`sdk/python` is `unleak-client`, a small client for an Unleak server. It needs only `httpx`
and runs on Python 3.9 and later, so apps, scripts and serverless functions can use Unleak
without installing it. See [its README](../sdk/python/README.md).

```python
from unleak_client import Unleak

unleak = Unleak("https://unleak.example.org")
unleak.redact("lease.pdf").save("lease.redacted.pdf")
report = unleak.check("from-the-bank.pdf")       # report.clean, report.findings (masked)
```

It covers redact (documents and photos at once; video, audio, long scans and name search
through a job it polls, cancelled if it outlasts `timeout`), check, redact_text, shield,
and Trace's mark, read and evidence. `AsyncUnleak` offers the same as coroutines, and
errors are typed (`Unsupported`, `TooLarge`, `RateLimited`, `JobFailed`, `TimedOut`). Install
it with `pip install ./sdk/python` until it is published. `tests/test_sdk.py` runs both
clients against a real Unleak server.

## S3: redact files as they arrive in a bucket

`integrations/s3` is an AWS Lambda function with an AWS SAM template. It creates a
private, encrypted bucket. Each file put under `inbox/` is redacted by your Unleak server,
and the copy is written under `redacted/` with the same path, as `NAME.redacted.EXT`.

- The original is tagged `unleak=redacted`, or deleted with `DeleteOriginal=true`.
  Originals expire after `OriginalsExpireDays` (7) either way.
- Files Unleak does not read are tagged `unleak=unsupported`, and files over `MAX_MB` are
  tagged `unleak=too-large`. If the server cannot be reached, the call fails, Lambda
  retries twice, and the file then goes to the failure queue.
- It also takes EventBridge's "Object Created" events, and can write to another bucket
  (`OUTPUT_BUCKET`).

```bash
cd integrations/s3
sam build && sam deploy --guided     # asks for UnleakServer, and optionally a token
```

The function sends files to your Unleak server, so the server must be reachable from the
Lambda function, over the internet or inside your VPC. `tests/test_s3_trigger.py` runs
the handler against simulated S3 (moto) and a real Unleak server. `cfn-lint` passes on the
template; it has not been deployed from here.

## Paperless-ngx: redact documents before they are stored

`integrations/paperless` has two scripts for [Paperless-ngx](https://docs.paperless-ngx.com).
They need only Python's standard library, which Paperless's image already has.

- **`unleak_pre_consume.py`** redacts each incoming document **before Paperless reads it**:
  Paperless hands it a working copy, and the script puts the redacted copy in its place.
  The stored file, the OCR text and the search index then never hold what was removed. A
  file Unleak does not read is left as it is. If Unleak cannot be reached, the document is
  taken unredacted and the log says so; with `UNLEAK_REQUIRED=true`, Paperless refuses it
  instead.
- **`unleak_post_consume.py`** checks each stored document and, if it holds personal data,
  tags it (`personal data`, or `UNLEAK_TAG`) and adds a note listing what was found,
  masked. Use it alone to find documents to deal with, or after the pre-consume script to
  see what is left.

With Docker Compose, mount the folder and set, in Paperless's `webserver` service:

```yaml
    volumes:
      - ./unleak-paperless:/usr/src/unleak:ro
    environment:
      PAPERLESS_PRE_CONSUME_SCRIPT: /usr/src/unleak/unleak_pre_consume.py
      PAPERLESS_POST_CONSUME_SCRIPT: /usr/src/unleak/unleak_post_consume.py
      UNLEAK_SERVER: https://unleak.example.org
      UNLEAK_KEEP_LAST_FOUR_AADHAAR: "true"      # optional
      PAPERLESS_API: http://localhost:8000       # for the post-consume script
      PAPERLESS_API_TOKEN: <a Paperless API token>
```

`tests/test_paperless.py` runs both scripts as Paperless does, as separate processes with
settings in the environment, against a real Unleak server and a stand-in Paperless API.

## Nextcloud: "Redact with Unleak" in the Files menu

`integrations/nextcloud` is a Nextcloud **ExApp**, run through Nextcloud's AppAPI. It adds two
entries to the Files app's menu for any file:

- **Redact with Unleak** saves a redacted copy beside the file (`NAME.redacted.EXT`, or
  `NAME.redacted (2).EXT` if that is taken) and notifies the person how much was removed.
  The original is not changed.
- **Check with Unleak** notifies the person what the file gives away, masked.

It needs AppAPI with a deploy daemon (Docker) on Nextcloud 30 or later. Build and push the
image from the repository's root, then register the app:

```bash
docker build -f integrations/nextcloud/Dockerfile -t ghcr.io/shivemn/unleak-nextcloud:0.1.0 .
docker push ghcr.io/shivemn/unleak-nextcloud:0.1.0
occ app_api:app:register unleak --info-xml integrations/nextcloud/appinfo/info.xml
```

`info.xml` declares `UNLEAK_SERVER` (and an optional `UNLEAK_TOKEN`) as the app's settings:
give your server's address there when AppAPI deploys it. Check `occ app_api:app:register
--help` on your Nextcloud for how your AppAPI version takes them.

The app keeps nothing. Each file goes to the Unleak server only while it is redacted, and
every call to the app must carry AppAPI's signature. `tests/test_nextcloud_app.py` runs
the app against a real Unleak server, with a stand-in for Nextcloud's files, notifications
and menu. `appinfo/info.xml` validates against Nextcloud's app-store schema. It has not
been installed in a Nextcloud from here.

## Slack and Microsoft Teams bots

Both run inside your Unleak server and are off until their settings are given. Files go
through a job, like an upload, and are gone once the copy is sent. Logs carry hashed IDs
only.

### Slack

- **Direct message:** send the Unleak app a file and the redacted copy comes back in the
  thread, with how much was removed.
- **Any message's files:** *⋯ → Redact with Unleak* sends you redacted copies in a direct
  message.
- **Watching channels** (`UNLEAK_SLACK_WATCH=true`): when someone shares a file holding
  personal data in a channel the app is in, only they are told, privately, with values
  masked. Nothing in the channel changes.

Create the app from `integrations/slack/manifest.yaml` (*api.slack.com/apps → Create New
App → From a manifest*), after replacing `unleak.example.org` with your server. Install it,
then set `UNLEAK_SLACK_BOT_TOKEN` (the `xoxb-` token) and `UNLEAK_SLACK_SIGNING_SECRET`.
Every request is checked against the signing secret and refused if it is more than five
minutes old. Repeated deliveries are handled once.

### Microsoft Teams

Send the Unleak bot a file in a personal chat (attached, or a picture pasted in). Teams
lets a bot send a file only with the person's consent, so the bot offers the redacted copy
on a consent card. On *Allow*, Teams gives a place in the person's OneDrive and the copy is
saved there. On *Decline* it is deleted at once. While it waits, the copy stays encrypted
in its job's scratch space and expires with the job. A copy can be accepted only in the
chat it was offered in.

1. Create an **Azure Bot** (multi-tenant, or single-tenant with `UNLEAK_TEAMS_TENANT`), set
   its messaging endpoint to `https://<your server>/v1/integrations/teams/messages`, and
   turn on the Microsoft Teams channel.
2. Set `UNLEAK_TEAMS_APP_ID` and `UNLEAK_TEAMS_APP_PASSWORD` (the bot's app ID and a client
   secret).
3. In `integrations/teams/manifest.json`, put the bot's app ID in `id` and `botId`, and your
   server's domain in `validDomains`. Zip it with `color.png` and `outline.png`, and upload
   it in Teams (*Apps → Manage your apps → Upload an app*), or in the Teams admin center for
   everyone.

Every request from Teams must carry a token signed with the Bot Framework's published keys,
for this bot's app ID, naming the service the reply goes to. Others are refused.

`tests/test_slack.py` and `tests/test_teams.py` run each bot against stand-ins for Slack's
Web API (with its upload flow) and for Microsoft's sign-in, Bot Connector and OneDrive upload
slot, with requests signed as Slack and Microsoft sign them. Neither bot has been installed
in a real workspace from here.

## Right-click "Redact with Unleak" on the desktop

```bash
unleak desktop install                                    # the work is done on this computer
unleak desktop install --server https://unleak.example.org  # or by your Unleak server
unleak desktop uninstall
```

This adds **Redact with Unleak** and **Check with Unleak** to the file manager's menu, for
the current user only, with no administrator rights:

- **Windows:** Explorer's menu for any file (on Windows 11, under *Show more options*). It
  runs through `pythonw`, so no console window opens.
- **macOS:** Finder → right-click → *Quick Actions*, as two Automator services in
  `~/Library/Services`.
- **Linux:** GNOME Files (*Scripts*), KDE Dolphin (a service menu) and Cinnamon Nemo (an
  action).

Redacting writes `NAME.redacted.EXT` beside each chosen file, or `NAME.redacted (2).EXT` if
that name is taken. It never changes the original. Checking lists what a file gives away,
masked. The result appears in a dialog (on Linux through `zenity`, `kdialog` or
`notify-send`, whichever is there).

`tests/test_desktop.py` installs the Linux entries and runs them as GNOME Files and Nemo run
them, locally and against a server. It also checks the Windows registry entries and the
macOS Quick Action as generated data. The Windows and macOS entries have not been tried on
those systems from here.
