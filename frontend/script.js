// ── Config ────────────────────────────────────────────────
const API_URL = "http://localhost:5000/chat";

// ── State ─────────────────────────────────────────────────
let isLoading = false;

// ── DOM refs ──────────────────────────────────────────────
const messagesEl = document.getElementById("messages");
const inputEl    = document.getElementById("userInput");
const sendBtn    = document.getElementById("sendBtn");

// ── Init ──────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  showWelcome();
  inputEl.focus();

  // Configure marked.js for code highlighting
  marked.setOptions({
    highlight: (code, lang) => {
      if (lang && hljs.getLanguage(lang)) {
        return hljs.highlight(code, { language: lang }).value;
      }
      return hljs.highlightAuto(code).value;
    },
    breaks: true,
    gfm: true,
  });
});

// ── Welcome screen ────────────────────────────────────────
function showWelcome() {
  messagesEl.innerHTML = `
    <div class="welcome">
      <div class="welcome-icon">🐍</div>
      <h1>PyBot</h1>
      <p>Your Python AI Tutor powered by RAG.<br/>
         Ask me anything about Python — from basics to advanced topics!</p>
    </div>
  `;
}

// ── Send message ──────────────────────────────────────────
async function sendMessage() {
  const question = inputEl.value.trim();
  if (!question || isLoading) return;

  // Clear welcome screen on first message
  const welcome = messagesEl.querySelector(".welcome");
  if (welcome) welcome.remove();

  // Add user bubble
  appendMessage("user", question);

  // Clear input
  inputEl.value = "";
  autoResize(inputEl);

  // Show typing indicator
  const typingId = showTyping();

  // Lock UI
  setLoading(true);

  try {
    const res = await fetch(API_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ question }),
    });

    const data = await res.json();
    removeTyping(typingId);

    if (data.status === "success") {
      appendMessage("bot", data.answer);
    } else {
      appendMessage("bot", `❌ ${data.error || "Something went wrong."}`, true);
    }

  } catch (err) {
    removeTyping(typingId);
    appendMessage(
      "bot",
      "❌ Could not connect to the server.\n\nMake sure `API.py` is running:\n```bash\npython API.py\n```",
      true
    );
  }

  setLoading(false);
  scrollToBottom();
}

// ── Append a message bubble ───────────────────────────────
function appendMessage(role, text, isError = false) {
  const now     = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const isUser  = role === "user";
  const avatar  = isUser ? "👤" : "🐍";
  const label   = isUser ? "You" : "PyBot";
  const content = isUser
    ? escapeHtml(text)
    : marked.parse(text);

  const el = document.createElement("div");
  el.className = `message ${role}`;
  el.innerHTML = `
    <div class="message-meta">
      <div class="avatar ${role}">${avatar}</div>
      <span>${label}</span>
      <span>${now}</span>
    </div>
    <div class="bubble ${isError ? "error" : ""}">${content}</div>
  `;

  messagesEl.appendChild(el);

  // Syntax highlight all code blocks in the new message
  el.querySelectorAll("pre code").forEach(block => hljs.highlightElement(block));

  scrollToBottom();
}

// ── Typing indicator ──────────────────────────────────────
function showTyping() {
  const id = "typing-" + Date.now();
  const el = document.createElement("div");
  el.className = "message bot";
  el.id = id;
  el.innerHTML = `
    <div class="message-meta">
      <div class="avatar bot">🐍</div>
      <span>PyBot</span>
      <span>thinking...</span>
    </div>
    <div class="typing-indicator">
      <span></span><span></span><span></span>
    </div>
  `;
  messagesEl.appendChild(el);
  scrollToBottom();
  return id;
}

function removeTyping(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// ── Helpers ───────────────────────────────────────────────
function setLoading(state) {
  isLoading        = state;
  sendBtn.disabled = state;
  inputEl.disabled = state;
}

function scrollToBottom() {
  setTimeout(() => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }, 50);
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/\n/g, "<br/>");
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 140) + "px";
}

function handleKey(e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function fillInput(text) {
  inputEl.value = text;
  inputEl.focus();
  autoResize(inputEl);
  // On mobile, close sidebar after clicking suggestion
  if (window.innerWidth <= 768) {
    document.getElementById("sidebar").classList.remove("open");
  }
}

function clearChat() {
  if (confirm("Clear the chat history?")) showWelcome();
}

function toggleSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (window.innerWidth <= 768) {
    sidebar.classList.toggle("open");
  } else {
    sidebar.classList.toggle("hidden");
  }
}
