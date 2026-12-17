/**
 * Unleak for Gmail: an add-on in Gmail's side panel.
 *
 * Open an email with attachments and press "Redact attachments": each file is sent to your
 * own Unleak server, and the panel gives a one-time link to each redacted copy. The add-on
 * keeps nothing; the server deletes each copy once it is downloaded, or when it expires.
 *
 * Set up (see docs/integrations.md): put your server's address in appsscript.json (twice) and
 * in the script property UNLEAK_SERVER. Gmail add-ons cannot change the attachments of a
 * draft, so this works on emails you have received or sent; the Outlook add-in and the
 * browser extension cover the moment of sending.
 */

const WAIT_SECONDS = 20; // how long one press waits before offering "Check again"
const DONE = ["ready", "failed", "expired", "destroyed"];

function server_() {
  const value = PropertiesService.getScriptProperties().getProperty("UNLEAK_SERVER");
  if (!value) throw new Error("Unleak is not set up: set the script property UNLEAK_SERVER to your Unleak server's address.");
  return value.replace(/\/+$/, "");
}

function waitSeconds_() {
  const value = PropertiesService.getScriptProperties().getProperty("UNLEAK_WAIT_SECONDS");
  return value === null || value === "" ? WAIT_SECONDS : Number(value);
}

function header_() {
  return CardService.newCardHeader().setTitle("Unleak").setSubtitle("Remove personal data from attachments");
}

function text_(text) {
  return CardService.newTextParagraph().setText(text);
}

function size_(bytes) {
  if (bytes < 1024) return bytes + " bytes";
  if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + " KB";
  return (bytes / 1024 / 1024).toFixed(1) + " MB";
}

function onHomepage() {
  return CardService.newCardBuilder()
    .setHeader(header_())
    .addSection(CardService.newCardSection().addWidget(text_(
      "Open an email with attachments to get copies with personal data removed: ID numbers, " +
      "phone numbers, emails, faces and more, including what is hidden in the file.")))
    .build();
}

function message_(e, id) {
  GmailApp.setCurrentMessageAccessToken(e.gmail.accessToken);
  return GmailApp.getMessageById(id);
}

function onGmailMessage(e) {
  const message = message_(e, e.gmail.messageId);
  const files = message.getAttachments({includeInlineImages: false, includeAttachments: true});
  const section = CardService.newCardSection();
  if (!files.length) {
    section.addWidget(text_("This email has no attachments."));
  } else {
    files.forEach(function (file) {
      section.addWidget(CardService.newDecoratedText().setText(file.getName()).setBottomLabel(size_(file.getSize())));
    });
    section.addWidget(CardService.newButtonSet().addButton(CardService.newTextButton()
      .setText("Redact attachments")
      .setTextButtonStyle(CardService.TextButtonStyle.FILLED)
      .setOnClickAction(CardService.newAction()
        .setFunctionName("redactAttachments")
        .setParameters({messageId: e.gmail.messageId})
        .setLoadIndicator(CardService.LoadIndicator.SPINNER))));
    section.addWidget(text_("<font color=\"#5c5c66\">Files go to your Unleak server only while they are " +
      "redacted. Each link works once.</font>"));
  }
  return [CardService.newCardBuilder().setHeader(header_()).addSection(section).build()];
}

// ---- talking to the Unleak server ------------------------------------------------------------

function json_(response) {
  try {
    return JSON.parse(response.getContentText());
  } catch (err) {
    return {};
  }
}

function why_(response, body) {
  if (response.getResponseCode() === 415) return "Unleak does not read this kind of file";
  if (response.getResponseCode() === 413) return "the file is larger than your Unleak server takes";
  if (response.getResponseCode() === 429) return "your Unleak server is busy; try again in a minute";
  const detail = body && body.detail;
  return typeof detail === "string" ? detail : "the Unleak server refused it (" + response.getResponseCode() + ")";
}

function submit_(server, blob) {
  const name = blob.getName() || "attachment";
  let response;
  try {
    response = UrlFetchApp.fetch(server + "/v1/jobs", {method: "post", payload: {file: blob}, muteHttpExceptions: true});
  } catch (err) {
    return {name: name, error: "your Unleak server could not be reached"};
  }
  const body = json_(response);
  if (response.getResponseCode() !== 202) return {name: name, error: why_(response, body)};
  return {name: name, id: body.id};
}

function poll_(server, job) {
  let response;
  try {
    response = UrlFetchApp.fetch(server + "/v1/jobs/" + encodeURIComponent(job.id), {muteHttpExceptions: true});
  } catch (err) {
    return; // try again on the next round
  }
  if (response.getResponseCode() === 404) {
    job.error = "the copy expired before it was collected; press Redact again";
    return;
  }
  const state = json_(response);
  if (state.state === "ready") {
    job.download = server + state.download + "&name=" + encodeURIComponent(job.name);
    job.edits = state.summary && typeof state.summary.edits === "number" ? state.summary.edits : null;
  } else if (DONE.indexOf(state.state) >= 0) {
    job.error = state.error || "the job " + state.state;
  }
}

function settled_(job) {
  return Boolean(job.error || job.download);
}

function wait_(server, jobs) {
  const until = Date.now() + waitSeconds_() * 1000;
  for (;;) {
    jobs.forEach(function (job) {
      if (!settled_(job)) poll_(server, job);
    });
    if (jobs.every(settled_) || Date.now() >= until) return jobs;
    Utilities.sleep(1500);
  }
}

// ---- actions -------------------------------------------------------------------------------

function redactAttachments(e) {
  const server = server_();
  const message = message_(e, e.parameters.messageId);
  const files = message.getAttachments({includeInlineImages: false, includeAttachments: true});
  const jobs = files.map(function (blob) { return submit_(server, blob); });
  return results_(wait_(server, jobs));
}

function checkAgain(e) {
  const server = server_();
  return results_(wait_(server, JSON.parse(e.parameters.jobs)));
}

function results_(jobs) {
  const section = CardService.newCardSection();
  jobs.forEach(function (job) {
    const row = CardService.newDecoratedText().setTopLabel(job.name).setWrapText(true);
    if (job.error) {
      row.setText("Not redacted: " + job.error + ".");
    } else if (!job.download) {
      row.setText("Still working…");
    } else {
      row.setText(job.edits === 0 ? "Nothing to remove was found."
        : job.edits === null ? "Personal data removed." : job.edits + (job.edits === 1 ? " item" : " items") + " removed.");
      row.setButton(CardService.newTextButton().setText("Download").setOpenLink(CardService.newOpenLink()
        .setUrl(job.download).setOpenAs(CardService.OpenAs.FULL_SIZE).setOnClose(CardService.OnClose.NOTHING)));
    }
    section.addWidget(row);
  });
  if (!jobs.every(settled_)) {
    const pending = jobs.map(function (job) {
      return {name: job.name, id: job.id, download: job.download, edits: job.edits, error: job.error};
    });
    section.addWidget(CardService.newButtonSet().addButton(CardService.newTextButton()
      .setText("Check again")
      .setOnClickAction(CardService.newAction()
        .setFunctionName("checkAgain")
        .setParameters({jobs: JSON.stringify(pending)})
        .setLoadIndicator(CardService.LoadIndicator.SPINNER))));
  } else {
    section.addWidget(text_("<font color=\"#5c5c66\">Each link works once; the copy is then deleted from your Unleak server.</font>"));
  }
  const card = CardService.newCardBuilder().setHeader(header_()).addSection(section).build();
  return CardService.newActionResponseBuilder()
    .setNavigation(CardService.newNavigation().updateCard(card))
    .build();
}
