"use strict";
/* Processing status in the header (design §20). Polls /api/queue for the whole page: every response goes out as
   a "vv:queue" event (detail = response), a failed request as "vv:queue-error". Send "vv:queue-refresh" after an
   action that changes the queue to have it read again at once. Also provides VV.queue: elapsed-time clocks. */
(function () {
  const { $, api } = window.VV;
  const BUSY_MS = 3000;
  const IDLE_MS = 10000;

  /* ---------------------------------------------------------------- elapsed time, ticking between polls */
  const clocks = new Map(); // element -> {prefix, base (s), at (ms)}

  /* m:ss / h:mm:ss, like the server's fmt_duration */
  function fmtSeconds(value) {
    const total = Math.max(0, Math.floor(value || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = String(total % 60).padStart(2, "0");
    return h ? h + ":" + String(m).padStart(2, "0") + ":" + s : m + ":" + s;
  }

  function setText(el, text) {
    if (el.textContent !== text) el.textContent = text;
  }

  const secondsOf = (c) => c.base + (performance.now() - c.at) / 1000;

  function drawClock(el, c) {
    setText(el, c.prefix + fmtSeconds(secondsOf(c)));
  }

  /* Show ``prefix`` + the time since a start ``seconds`` ago and keep it running; null stops and clears it. */
  function clock(el, seconds, prefix) {
    if (seconds === null || seconds === undefined) {
      clocks.delete(el);
      setText(el, "");
      return;
    }
    let c = clocks.get(el);
    // The server sends whole seconds: keep our own count unless it is really off (no jumping back and forth).
    if (!c || Math.abs(secondsOf(c) - seconds) > 1.5) c = { base: seconds, at: performance.now() };
    c.prefix = prefix || "";
    clocks.set(el, c);
    drawClock(el, c);
  }

  setInterval(() => {
    clocks.forEach((c, el) => {
      if (!el.isConnected) clocks.delete(el);
      else if (!document.hidden) drawClock(el, c);
    });
  }, 1000);

  window.VV.queue = { clock, fmtSeconds, setText, last: null };

  /* ---------------------------------------------------------------- header indicator */
  const link = $("#activity");
  const text = $("#activity-text");
  if (!link || !text) return;

  function describe(data) {
    const parts = [];
    const r = data.running;
    if (r) parts.push("「" + r.title + "」：" + r.status_line);
    if (data.question) parts.push("「" + data.question.title + "」への質問に回答しています");
    if (!parts.length && data.waiting.length) {
      parts.push("「" + data.waiting[0].title + "」：" + data.waiting[0].status_line);
    }
    return parts.join("／");
  }

  function show(state, label, detail) {
    if (link.dataset.state !== state) link.dataset.state = state;
    setText(text, label);
    const title = detail || label;
    if (link.title !== title) link.title = title;
    const aria = "処理状況：" + label + (detail ? "。" + detail : "");
    if (link.getAttribute("aria-label") !== aria) link.setAttribute("aria-label", aria);
  }

  const isRunning = (data) => Boolean(data.running || data.question);
  const isWaiting = (data) => data.waiting.length > 0 || data.questions_waiting > 0;

  /* ---------------------------------------------------------------- polling */
  let timer = null;
  let loading = false;
  let again = false; // asked for a refresh while a request was on its way
  let busy = false;

  async function poll() {
    clearTimeout(timer);
    if (document.hidden) return;
    if (loading) {
      again = true;
      return;
    }
    loading = true;
    again = false;
    let data = null;
    try {
      data = await api("GET", "/api/queue");
    } catch (e) {
      /* shown below */
    }
    loading = false;
    if (again) {
      poll(); // this response may be from before the action
      return;
    }
    if (data && Array.isArray(data.waiting)) {
      const running = isRunning(data);
      busy = running || isWaiting(data);
      show(running ? "running" : busy ? "waiting" : "idle", data.summary_label, describe(data));
      window.VV.queue.last = data;
      document.dispatchEvent(new CustomEvent("vv:queue", { detail: data }));
    } else {
      show("error", "状態を取得できません", "");
      window.VV.queue.last = null;
      document.dispatchEvent(new CustomEvent("vv:queue-error"));
    }
    clearTimeout(timer);
    if (!document.hidden) timer = setTimeout(poll, busy ? BUSY_MS : IDLE_MS);
  }

  document.addEventListener("vv:queue-refresh", poll);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearTimeout(timer);
    else poll();
  });
  poll();
})();
