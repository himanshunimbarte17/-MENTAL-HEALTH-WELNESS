(() => {
  const panel = document.getElementById("chatPanel");
  const input = document.getElementById("chatInput");
  const messages = document.getElementById("chatMessages");

  const history = [];

  const addMessage = (text, who) => {
    const bubble = document.createElement("div");
    bubble.className = `chat-msg ${who}`;
    bubble.textContent = text;
    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
  };

  const send = document.querySelector("#chatForm button");

  const resize = document.getElementById("chatResize");
  const setBig = (big) => {
    panel.classList.toggle("big", big);
    const label = big ? "Make chat smaller" : "Make chat bigger";
    resize.title = label;
    resize.setAttribute("aria-label", label);
  };
  resize.addEventListener("click", () => setBig(!panel.classList.contains("big")));

  // The robot icon cycles: closed -> small -> big -> closed.
  document.getElementById("chatToggle").addEventListener("click", () => {
    if (panel.classList.contains("hidden")) {
      setBig(false);
      panel.classList.remove("hidden");
    } else if (!panel.classList.contains("big")) {
      setBig(true);
    } else {
      panel.classList.add("hidden");
      return;
    }
    input.focus();
  });
  document.getElementById("chatClose").addEventListener("click", () => panel.classList.add("hidden"));

  document.getElementById("chatForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message || send.disabled) return;
    addMessage(message, "user");
    input.value = "";
    send.disabled = true;
    const typing = document.createElement("div");
    typing.className = "chat-msg bot typing";
    typing.setAttribute("aria-label", "Generating answer");
    typing.innerHTML = "<span>.</span><span>.</span><span>.</span>";
    messages.appendChild(typing);
    messages.scrollTop = messages.scrollHeight;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history: history.slice(-10), photo: window.lastExpression }),
      });
      const data = await response.json();
      addMessage(data.reply || data.error, "bot");
      if (data.reply) history.push({ role: "user", content: message }, { role: "assistant", content: data.reply });
    } catch {
      addMessage("Could not reach the server. Please try again.", "bot");
    } finally {
      typing.remove();
      send.disabled = false;
    }
  });
})();
