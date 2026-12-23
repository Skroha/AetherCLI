// Per-session bearer token injected by the local server in the page URL.
const AETHER_TOKEN = (() => {
  try {
    return new URLSearchParams(window.location.search).get("token") || "";
  } catch (_) {
    return "";
  }
})();

function authFetch(input, init) {
  const opts = Object.assign({}, init || {});
  const headers = new Headers(opts.headers || {});
  if (AETHER_TOKEN) headers.set("Authorization", "Bearer " + AETHER_TOKEN);
  opts.headers = headers;
  return fetch(input, opts);
}

const messagesEl = document.getElementById("messages");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const orbEl = document.getElementById("ai-orb");
const shellEl = document.getElementById("shell");
let busy = false;
let renderedInitial = false;
const NAME_SKIP_STORAGE_KEY = "aether.nameOnboardingSkipped";

// Local calendar date (never UTC) so UTC+6 late-night/early-morning stays on the right day.
function localIsoDate(date = new Date()) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function isNameOnboardingSkipped() {
  if (window._namePromptDismissed) return true;
  try {
    return sessionStorage.getItem(NAME_SKIP_STORAGE_KEY) === "1";
  } catch (_) {
    return false;
  }
}

function rememberNameOnboardingSkip() {
  window._namePromptDismissed = true;
  try {
    sessionStorage.setItem(NAME_SKIP_STORAGE_KEY, "1");
  } catch (_) {}
}

function escapeHtml(s) {
  return (s || "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

function isNearBottom() {
  return (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) < 88;
}

function smoothScrollToBottom(force = false) {
  if (force || isNearBottom()) {
    messagesEl.scrollTo({ top: messagesEl.scrollHeight, behavior: "smooth" });
  }
}

function renderMarkdown(text, markLastLine = false) {
  let html = escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  const lines = html.split("\n");
  let out = [];
  let inList = false;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const isLast = markLastLine && i === lines.length - 1 && line.trim().length > 0;
    if (line.trim().startsWith("- ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li${isLast ? ' class="stream-line"' : ""}>${line.trim().slice(2)}</li>`);
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(isLast ? `<span class="stream-line">${line}</span>` : line);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("<br>").replace(/<ul><br>/g, "<ul>").replace(/<br><\/ul>/g, "</ul>").replace(/<\/li><br>/g, "</li>");
}

function appendBubble(role, text) {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  div.innerHTML = renderMarkdown(text);
  messagesEl.appendChild(div);
  smoothScrollToBottom(true);
  return div;
}

function setThinking(state) {
  busy = state;
  sendBtn.disabled = state;
  orbEl.classList.toggle("thinking", state);
}

function formatBdTime(isoDateStr) {
  // Bangladesh Time is UTC+6
  const bd = new Date(isoDateStr);
  bd.setHours(bd.getHours() + 6);
  const ifmt = new Intl.DateTimeFormat('en-US', {
    year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit', hour12: true,
    timeZone: 'Etc/GMT-6'
  });
  const parts = ifmt.formatToParts(bd);
  const y = parts.find(p => p.type === 'year').value;
  const m = parts.find(p => p.type === 'month').value;
  const d = parts.find(p => p.type === 'day').value;
  const h = parts.find(p => p.type === 'hour').value;
  const mi = parts.find(p => p.type === 'minute').value;
  const ampm = parts.find(p => p.type === 'ampm').value;
  const dateStr = `${y}-${m.padStart(2,'0')}-${d.padStart(2,'0')}`;
  const timeStr = `${h.padStart(2,'0')}:${mi.padStart(2,'0')} ${ampm}`;
  return { date: dateStr, time: timeStr };
}

// Bangladesh Time offset in hours (Asia/Dhaka = UTC+6)
const BD_OFFSET_HOURS = 6;

// Online-time sync state (laptop-off/on recovery support).
let timeOffsetMs = 0;   // online_now_ms - Date.now()
let timeOnline = false; // whether we successfully synced online

// Fetch real current time in Bangladesh Time so that time spent with the
// laptop powered off is automatically subtracted upon reopening.
// Falls back silently to the local system clock when offline.
async function syncOnlineTime() {
  try {
    const res = await fetch('https://worldtimeapi.org/api/timezone/Asia/Dhaka', {
      mode: 'cors',
      signal: AbortSignal.timeout(3000),
    });
    if (!res.ok) throw new Error('bad response');
    const data = await res.json();
    const nowMs = new Date(data.datetime).getTime();
    timeOffsetMs = nowMs - Date.now();
    timeOnline = true;
  } catch (_) {
    // No internet or fetch failed: fall back to local system clock.
    timeOffsetMs = 0;
    timeOnline = false;
  }
}

// Current time including the online offset (0 when offline).
function nowOffsetMs() {
  return Date.now() + timeOffsetMs;
}

// Compute the absolute target timestamp (ms since epoch) in BD time from
// due_date ("YYYY-MM-DD") and optional due_time ("HH:MM", 24-hour).
// Defaults to 23:59:00+06:00 when no time is chosen.
function computeTargetTsMs(dueDate, dueTime) {
  const hhmm = dueTime || '23:59';
  const iso = `${dueDate}T${hhmm}:00+06:00`;
  const d = new Date(iso);
  return isNaN(d.getTime()) ? null : d.getTime();
}

// Compute live remaining time for a task. Returns {status, left, overdue}.
// status: 'overdue' | 'pending' | 'done' (caller filters done tasks out).
function computeRemaining(task) {
  if (!task.due_date) return null;
  const targetMs = computeTargetTsMs(task.due_date, task.due_time || null);
  if (targetMs === null) return null;
  const remainingMs = targetMs - nowOffsetMs();
  if (remainingMs <= 0) {
    return { status: 'overdue', left: 'Overdue', targetMs };
  }
  const totalSec = Math.floor(remainingMs / 1000);
  const days = Math.floor(totalSec / 86400);
  const hours = Math.floor((totalSec % 86400) / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  let leftStr;
  if (days > 0) {
    leftStr = `${days}d ${hours}h ${mins}m left`;
  } else if (hours > 0) {
    leftStr = `${hours}h ${mins}m left`;
  } else {
    leftStr = `${mins}m left`;
  }
  return { status: 'pending', left: leftStr, targetMs };
}

// Render countdown text inside a task item's meta area.
function renderTaskCountdown(el, task) {
  const meta = el.querySelector('.task-meta');
  if (!meta) return;
  const cd = computeRemaining(task);
  if (!cd) {
    meta.innerHTML = '';
    return;
  }
  meta.innerHTML = cd.left;
}
