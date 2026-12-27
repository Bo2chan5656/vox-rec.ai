"use strict";
/* Session page: ask the AI about this recording (design.md section 17).
   Answers are model output: they are only ever inserted as text nodes, never as HTML. */
(function () {
  const { $, api, toast } = window.VV;
  const card = $("#qa-card");
  const root = $("#session");
  if (!card || !root) return;

  const sid = root.dataset.sid;
  const offsetMs = parseInt(root.dataset.offsetMs || "0", 10);
  const player = $("#player");
  const base = "/api/sessions/" + encodeURIComponent(sid) + "/qa";
  const POLL_MS = 2000;
  const EXCERPT_NOTE = "文字起こしが長いため、質問に関係しそうな部分だけを参照しました。";
  const COLAB_WAIT_NOTE = "最初の質問は Colab の VM の準備に数分かかります。";
  const CONFIRM_COLAB =
    "この録音の要約・文字起こし・メモのテキストを Google Colab に送って回答を作ります。よろしいですか？";
  const CONFIRM_CLEAR = "この録音の質問と答えをすべて消します。よろしいですか？";

  const el = {
    list: $("#qa-list"),
    empty: $("#qa-empty"),
    clear: $("#qa-clear"),
    vm: $("#qa-vm"),
    vmText: $("#qa-vm-text"),
    release: $("#qa-release"),
    form: $("#qa-form"),
    question: $("#qa-question"),
    location: $("#qa-location"),
    submit: $("#qa-submit"),
    hint: $("#qa-colab-hint"),
  };
  const colabEnabled = card.dataset.colabEnabled === "true";
  const summarizeIsLocal = card.dataset.summarizeLocation !== "colab";

  let messages = [];
  let vm = { open: false };
  let runner = { running: false, session_id: null };
  let timer = null;
  let inflight = false;
  let sending = false;
  let firstRender = true;
  let lastSignature = null;
  let colabConfirmed = false;

  /* ---------------------------------------------------------------- rendering */
  const TS_RE = /\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]/g;

  function seekTo(ms) {
    if (!player) return;
    player.currentTime = Math.max(0, (ms - offsetMs) / 1000);
    player.play().catch(() => {});
  }

  function pad(n) {
    return String(n).padStart(2, "0");
  }

  function formatTs(ms) {
    const s = Math.floor(ms / 1000);
    return pad(Math.floor(s / 3600)) + ":" + pad(Math.floor((s % 3600) / 60)) + ":" + pad(s % 60);
  }

  /* Append `text` to `parent` as text nodes; [HH:MM:SS] / [MM:SS] become seek buttons. */
  function appendWithTimestamps(parent, text) {
    let last = 0;
    TS_RE.lastIndex = 0;
    let m;
    while ((m = TS_RE.exec(text)) !== null) {
      if (!player) continue; // no audio on this page: leave the time as plain text
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const h = m[1] ? parseInt(m[1], 10) : 0;
      const ms = ((h * 60 + parseInt(m[2], 10)) * 60 + parseInt(m[3], 10)) * 1000;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "qa-ts";
      btn.textContent = m[0];
      btn.title = formatTs(ms) + " から再生";
      btn.addEventListener("click", () => seekTo(ms));
      parent.appendChild(btn);
      last = m.index + m[0].length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function div(className, text) {
    const d = document.createElement("div");
    d.className = className;
    if (text !== undefined) d.textContent = text;
    return d;
  }

  function who(label) {
    const s = document.createElement("span");
    s.className = "qa-who";
    s.textContent = label;
    return s;
  }

  function pendingText(m) {
    if (runner.running && runner.session_id && runner.session_id !== sid) {
      return "ほかの処理が終わってから回答します。";
    }
    return "順番待ち…";
  }

  function metaText(m) {
    const parts = [];
    if (m.location_label) parts.push(m.location_label);
    if (m.model) parts.push(m.model);
    if (m.state === "done" && m.context_mode === "excerpt") parts.push(EXCERPT_NOTE);
    return parts.join("・");
  }

  function renderItem(m) {
    const li = document.createElement("li");
    li.className = "qa-item";
    li.dataset.id = String(m.id);
    li.dataset.state = m.state;

    const q = div("qa-q");
    q.appendChild(who("質問"));
    q.appendChild(div("qa-text", m.question));
    li.appendChild(q);

    const a = div("qa-a");
    a.appendChild(who("AI"));
    const body = div("qa-text");
    let busyNote = null;
    if (m.state === "done") {
      appendWithTimestamps(body, m.answer || "");
    } else if (m.state === "failed") {
      body.classList.add("qa-error");
      body.textContent = m.error || "回答できませんでした。";
    } else if (m.state === "cancelled") {
      body.classList.add("muted");
      body.textContent = "中止しました";
    } else if (m.state === "running") {
      body.classList.add("muted");
      body.textContent = "回答を作成中…";
      if (m.location === "colab") busyNote = COLAB_WAIT_NOTE;
    } else {
      body.classList.add("muted");
      body.textContent = pendingText(m);
      if (m.location === "colab") busyNote = COLAB_WAIT_NOTE;
    }
    a.appendChild(body);
    if (busyNote) a.appendChild(div("qa-meta muted small", busyNote));

    const meta = metaText(m);
    if (meta) a.appendChild(div("qa-meta muted small", meta));

    if (m.state === "failed") {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "btn small-btn qa-retry";
      retry.textContent = "もう一度";
      retry.addEventListener("click", () => send(m.question, m.location, retry));
      a.appendChild(retry);
    }
    li.appendChild(a);
    return li;
  }

  function signature() {
    return JSON.stringify([messages, runner.running, runner.session_id]);
  }

  function nearBottom() {
    const l = el.list;
    return l.hidden || l.scrollHeight - l.scrollTop - l.clientHeight < 48;
  }

  function renderList(forceScroll) {
    const sig = signature();
    if (sig === lastSignature && !forceScroll) return;
    lastSignature = sig;
    const stick = firstRender || forceScroll || nearBottom();
    el.list.replaceChildren(...messages.map(renderItem));
    el.list.hidden = messages.length === 0;
    el.empty.hidden = messages.length !== 0;
    el.clear.hidden = messages.length === 0;
    if (stick) el.list.scrollTop = el.list.scrollHeight;
    firstRender = false;
  }

  function hhmm(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return pad(d.getHours()) + ":" + pad(d.getMinutes());
  }

  function renderVm() {
    el.vm.hidden = !(vm && vm.open);
    if (!vm || !vm.open) return;
    const t = hhmm(vm.idle_until);
    el.vmText.textContent = "Colab の VM を使用中" + (t ? "（" + t + " ごろ自動で返却）" : "");
  }

  function needsPoll() {
    return !!(vm && vm.open) || messages.some((m) => m.state === "pending" || m.state === "running");
  }

  function applyData(data) {
    messages = Array.isArray(data.messages) ? data.messages : [];
    vm = data.vm || { open: false };
    runner = data.runner || { running: false, session_id: null };
    renderList(false);
    renderVm();
  }

  /* ---------------------------------------------------------------- loading / polling */
  function schedule() {
    clearTimeout(timer);
    timer = null;
    if (document.hidden || !needsPoll()) return;
    timer = setTimeout(refresh, POLL_MS);
  }

  async function refresh(quiet) {
    if (inflight) return;
    inflight = true;
    clearTimeout(timer);
    try {
      applyData(await api("GET", base));
    } catch (e) {
      if (quiet !== true && firstRender) toast(e.message, "error");
      /* keep polling while something is waiting; the server may be restarting */
    } finally {
      inflight = false;
      schedule();
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(timer);
      timer = null;
    } else {
      refresh(true);
    }
  });

  /* ---------------------------------------------------------------- sending */
  function updateSubmit() {
    el.submit.disabled = sending || el.question.value.trim() === "";
  }

  function updateHint() {
    el.hint.hidden = !(colabEnabled && el.location.value === "colab");
  }

  async function send(question, location, retryBtn) {
    if (sending) return false;
    if (location === "colab" && summarizeIsLocal && !colabConfirmed) {
      if (!window.confirm(CONFIRM_COLAB)) return false;
      colabConfirmed = true;
    }
    sending = true;
    updateSubmit();
    if (retryBtn) retryBtn.disabled = true;
    try {
      const data = await api("POST", base, { question, location });
      const m = data && data.message;
      if (m) {
        messages = messages.filter((x) => x.id !== m.id).concat([m]);
        renderList(true);
        const last = el.list.lastElementChild;
        if (last) last.scrollIntoView({ block: "nearest" });
      }
      refresh(true);
      return true;
    } catch (e) {
      toast(e.message, "error");
      if (retryBtn) retryBtn.disabled = false;
      return false;
    } finally {
      sending = false;
      updateSubmit();
    }
  }

  el.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = el.question.value.trim();
    if (!question) return;
    const ok = await send(question, el.location.value);
    if (ok) {
      el.question.value = "";
      updateSubmit();
    }
  });

  el.question.addEventListener("input", updateSubmit);
  el.question.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.isComposing) {
      e.preventDefault();
      if (!el.submit.disabled) el.form.requestSubmit();
    }
  });
  el.location.addEventListener("change", updateHint);

  /* ---------------------------------------------------------------- clear / release */
  el.clear.addEventListener("click", async () => {
    if (!window.confirm(CONFIRM_CLEAR)) return;
    try {
      await api("DELETE", base);
      applyData(await api("GET", base));
      schedule();
    } catch (e) {
      toast(e.message, "error");
    }
  });

  el.release.addEventListener("click", async () => {
    el.release.disabled = true;
    try {
      await api("POST", "/api/qa/release");
      toast("Colab の VM の返却を依頼しました。");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      el.release.disabled = false;
      refresh(true);
    }
  });

  /* ---------------------------------------------------------------- start */
  const initial = card.dataset.defaultLocation;
  if (colabEnabled && initial === "colab") el.location.value = "colab";
  updateSubmit();
  updateHint();
  refresh();
})();
