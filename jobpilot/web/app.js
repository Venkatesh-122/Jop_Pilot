// JobPilot web page. Plain JavaScript: no framework and no build step.
//
// The page does four things, each one a call to the API:
//   1. find out which user it acts as     GET    /demo-user
//   2. send a chat message                POST   /chat
//   3. show the jobs the reply mentions   GET    /jobs/{id}
//   4. list, save and remove saved jobs   GET, PUT, DELETE  /users/{id}/saved-jobs

"use strict";

// ---------------------------------------------------------------- what the page remembers

let userId = null; // set by refreshProfile() when the page opens
let conversationId = null; // null means the next message starts a new conversation
let savedIds = new Set(); // ids of saved jobs, so the buttons can say "Saved"

const find = (id) => document.getElementById(id);

// ---------------------------------------------------------------- helpers

// Call the API and return its JSON. Throws an Error with a readable message on failure.
async function callApi(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  if (response.status === 204) return null; // success with nothing to return
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(data?.error?.message ?? "The server had a problem. Please try again in a minute.");
  }
  return data;
}

// Create an element: make("p", "note", "Hello") is <p class="note">Hello</p>.
// Text is added as text, never as HTML, so a message can't inject code into the page.
function make(tag, className = "", ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children);
  return element;
}

// The button is disabled while its action runs; if the action fails, the reason appears next to it.
function makeButton(label, action) {
  const button = make("button", "", label);
  const problem = make("span", "error");
  problem.setAttribute("role", "alert");
  button.type = "button";
  button.addEventListener("click", async () => {
    problem.remove();
    button.disabled = true;
    try {
      await action();
    } catch (error) {
      problem.textContent = error.message;
      button.after(problem);
    } finally {
      button.disabled = false;
    }
  });
  return button;
}

// ---------------------------------------------------------------- turning job data into words

// "full_time" -> "Full time"
function words(value) {
  const text = value.replaceAll("_", " ");
  return text[0].toUpperCase() + text.slice(1);
}

function describePlace(job) {
  const place = [job.location_city, job.location_country].filter(Boolean).join(", ");
  return `${place} (${words(job.work_mode).toLowerCase()})`;
}

// Indian salaries read as ₹12L (lakh), the others as $130K.
function describeSalary(job) {
  if (job.salary_min === null && job.salary_max === null) return "Salary not given";
  const format = new Intl.NumberFormat(job.salary_currency === "INR" ? "en-IN" : "en-US", {
    style: "currency",
    currency: job.salary_currency,
    notation: "compact",
    maximumFractionDigits: 1,
  });
  if (job.salary_max === null) return `From ${format.format(job.salary_min)} a year`;
  if (job.salary_min === null) return `Up to ${format.format(job.salary_max)} a year`;
  return `${format.format(job.salary_min)} to ${format.format(job.salary_max)} a year`;
}

// ---------------------------------------------------------------- chat

function addMessage(kind, text) {
  const message = make("div", `message ${kind}`, make("p", "", text));
  find("messages").append(message);
  return message;
}

async function sendMessage(text) {
  find("welcome").hidden = true;
  setBusy(true);
  const question = addMessage("from-user", text);
  const answer = addMessage("from-bot waiting", "Searching…");
  question.scrollIntoView({ block: "start" });

  // Free hosting puts the server to sleep when nobody uses it; explain a long wait.
  const slowTimer = setTimeout(() => {
    answer.firstChild.textContent = "Still working. The server may be waking up, which can take a minute.";
  }, 6000);

  try {
    const body = { user_id: userId, message: text };
    if (conversationId) body.conversation_id = conversationId;
    const data = await callApi("POST", "/chat", body);
    conversationId = data.conversation_id;
    // Fetch all the mentioned jobs at the same time, then show everything together.
    // A job that fails to load is left out: the reply itself is still worth showing.
    const jobs = await Promise.all(
      data.reply.job_ids.map((id) => callApi("GET", `/jobs/${id}`).catch(() => null)),
    );
    answer.replaceWith(makeAnswer(data.reply, jobs.filter(Boolean)));
    // The agent may have saved a job or updated the profile. If this fails, the old text stays.
    Promise.all([refreshSaved(), refreshProfile()]).catch(() => {});
  } catch (error) {
    answer.className = "message error";
    answer.firstChild.textContent = error.message;
    find("message").value = text; // so the visitor can send it again
  } finally {
    clearTimeout(slowTimer);
    setBusy(false);
    question.scrollIntoView({ block: "start" });
  }
}

function makeAnswer(reply, jobs) {
  const answer = make("div", "message from-bot", make("p", "", reply.message));
  if (jobs.length > 0) answer.append(make("ul", "jobs", ...jobs.map(makeJobRow)));
  if (reply.follow_up_question) answer.append(make("p", "", reply.follow_up_question));
  return answer;
}

function setBusy(busy) {
  find("send").disabled = busy;
  find("message").disabled = busy;
  find("new-chat").disabled = busy;
  for (const example of document.querySelectorAll("#examples button")) example.disabled = busy;
  // Put the cursor back in the box, but not on phones: it would open the keyboard over the answer.
  if (!busy && matchMedia("(hover: hover)").matches) find("message").focus({ preventScroll: true });
}

function startNewChat() {
  conversationId = null;
  for (const message of document.querySelectorAll("#messages .message")) message.remove();
  find("welcome").hidden = false;
  find("message").value = "";
  showSavedPanel(false);
  find("message").focus();
}

// ---------------------------------------------------------------- jobs

function makeJobRow(job) {
  return make(
    "li",
    "",
    make("h3", "", job.title),
    make("p", "", `${job.company.name}, ${describePlace(job)}`),
    make("p", "muted", `${describeSalary(job)}. ${words(job.experience_level)} level.`),
    make("p", "muted", job.skills.join(", ")),
    make("div", "actions", makeButton("Details", () => showJob(job)), makeSaveButton(job.id)),
  );
}

function showJob(job) {
  const years = job.max_experience_years === null
    ? `${job.min_experience_years}+ years`
    : `${job.min_experience_years} to ${job.max_experience_years} years`;
  const posted = new Date(job.posted_at).toLocaleDateString("en-GB", { dateStyle: "medium" });

  const title = make("h2", "", job.title);
  title.id = "job-title";
  find("job-content").replaceChildren(
    title,
    make("p", "", `${job.company.name}, ${describePlace(job)}`),
    make("p", "muted", `${describeSalary(job)}. ${words(job.employment_type)}. ${years} of experience.`),
    make("p", "muted", `Skills: ${job.skills.join(", ")}`),
    make("p", "muted", `Posted ${posted}${job.is_active ? "" : ". This job is closed."}`),
    ...makeDescription(job.description),
    make("div", "actions", makeSaveButton(job.id), makeButton("Close", () => find("job-dialog").close())),
  );
  find("job-dialog").showModal();
  find("job-dialog").scrollTop = 0;
}

// A description is blocks separated by blank lines: a heading line, then text or "- " items.
function makeDescription(description) {
  const elements = [];
  for (const block of description.split(/\n\s*\n/)) {
    const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
    if (lines.length > 1) elements.push(make("h3", "", lines.shift()));
    const items = lines.filter((line) => line.startsWith("- "));
    const text = lines.filter((line) => !line.startsWith("- "));
    if (text.length > 0) elements.push(make("p", "", text.join(" ")));
    if (items.length > 0) elements.push(make("ul", "", ...items.map((item) => make("li", "", item.slice(2)))));
  }
  return elements;
}

// ---------------------------------------------------------------- saved jobs

function makeSaveButton(jobId) {
  const button = makeButton("", async () => {
    const method = savedIds.has(jobId) ? "DELETE" : "PUT";
    await callApi(method, `/users/${userId}/saved-jobs/${jobId}`);
    await refreshSaved();
  });
  button.dataset.saveJob = jobId;
  labelSaveButton(button);
  return button;
}

function labelSaveButton(button) {
  const saved = savedIds.has(Number(button.dataset.saveJob));
  button.textContent = saved ? "Saved" : "Save";
  button.setAttribute("aria-pressed", String(saved));
}

// Reload the saved list, then update every Save button on the page to match it.
async function refreshSaved() {
  const page = await callApi("GET", `/users/${userId}/saved-jobs?limit=50`);
  savedIds = new Set(page.items.map((item) => item.job_id));

  find("saved-list").replaceChildren(...page.items.map(makeSavedRow));
  find("saved-empty").hidden = page.items.length > 0;
  find("toggle-saved").textContent = `Saved (${page.total})`;
  document.querySelectorAll("[data-save-job]").forEach(labelSaveButton);
}

function makeSavedRow(item) {
  const open = makeButton("Details", async () => showJob(await callApi("GET", `/jobs/${item.job_id}`)));
  const remove = makeButton("Remove", async () => {
    await callApi("DELETE", `/users/${userId}/saved-jobs/${item.job_id}`);
    await refreshSaved();
  });
  return make(
    "li",
    "",
    make("h3", "", item.title),
    make("p", "muted", `${item.company}, ${describePlace(item)}${item.is_active ? "" : ". Closed"}`),
    make("div", "actions", open, remove),
  );
}

function showSavedPanel(show) {
  document.body.classList.toggle("show-saved", show);
  find("toggle-saved").setAttribute("aria-expanded", String(show));
}

// ---------------------------------------------------------------- profile

async function refreshProfile() {
  const user = await callApi("GET", "/demo-user");
  userId = user.user_id;
  let text = `${user.headline ?? user.full_name ?? "Demo user"}.`;
  if (user.skills.length > 0) {
    const skills = new Intl.ListFormat("en", { type: "disjunction" }).format(user.skills); // "A, B, or C"
    text += ` Jobs that need ${skills} are ranked higher.`;
  }
  find("profile").textContent = text;
}

// ---------------------------------------------------------------- start

async function start() {
  setBusy(true);
  try {
    const [health] = await Promise.all([callApi("GET", "/health"), refreshProfile()]);
    if (health.llm_provider === "offline") {
      find("mode-note").textContent =
        "Type a job title, a skill, or both. No AI model is connected right now, so each message runs a keyword search.";
    }
    await refreshSaved();
    setBusy(false);
  } catch (error) {
    // Leave the form disabled: without a user there is nothing to send.
    find("profile").textContent = "The profile could not be loaded.";
    addMessage("error", `${error.message} Reload the page to try again.`);
  }
}

find("chat-form").addEventListener("submit", (event) => {
  event.preventDefault(); // stay on this page instead of doing a normal form submit
  const text = find("message").value.trim();
  if (!text) return;
  find("message").value = "";
  showSavedPanel(false);
  sendMessage(text);
});

for (const example of document.querySelectorAll("#examples button")) {
  example.addEventListener("click", () => {
    find("message").value = example.textContent;
    find("chat-form").requestSubmit();
  });
}

find("new-chat").addEventListener("click", startNewChat);
find("toggle-saved").addEventListener("click", () => {
  showSavedPanel(!document.body.classList.contains("show-saved"));
});

start();
