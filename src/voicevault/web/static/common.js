"use strict";
/* Shared helpers and the recorder panel (UI-05, SEC-07). Vanilla JS, no dependencies. */
(function () {
  const $ = (sel, root) => (root || document).querySelector(sel);

  function errorText(data, res) {
    if (data && typeof data.detail === "string") return data.detail;
    if (data && Array.isArray(data.detail)) {
      return "入力が正しくありません: " + data.detail.map((d) => d.msg).join(" / ");
    }
    return "エラーが発生しました（HTTP " + res.status + "）。";
  }

  async function api(method, url, body) {
    const opts = { method, headers: { "X-VoiceVault": "1" } };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    let res;
    try {
      res = await fetch(url, opts);
    } catch (e) {
      throw new Error("サーバーに接続できません。");
    }
    let data = null;
    try {
      data = await res.json();
    } catch (e) {
      /* empty or non-JSON body */
    }
    if (!res.ok) {
      const err = new Error(errorText(data, res));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  let toastTimer = null;
  function toast(message, kind) {
    const el = $("#toast");
    if (!el) return;
    el.textContent = message;
    el.className = "toast" + (kind === "error" ? " error" : "");
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.hidden = true;
    }, kind === "error" ? 8000 : 4000);
  }

  window.VV = { $, api, toast };

  /* ---------------------------------------------------------------- recorder panel */
  const panel = $("#recorder");
  if (!panel) return;

  // Every recorder state (idle | waiting | recording | suspended | paused | error) plus "stopped"
  // (no service running) has a Japanese label.
  const STATE_LABELS = {
    idle: "待機中",
    waiting: "TX待ち",
    recording: "録音中",
    paused: "一時停止",
    suspended: "切断中（再接続待ち）",
    stopped: "停止中",
    error: "エラー",
  };
  const KIND_LABELS = { manual: "手動", auto: "自動" };
  // Which buttons are shown in each state.
  const BUTTONS = {
    recording: ["pause", "stop"],
    paused: ["resume", "stop"],
    suspended: ["stop"],
    idle: ["start"],
    waiting: ["start"],
    stopped: ["start"],
    error: ["start", "stop"],
  };
  const MIN_DB = -70;
  const baseTitle = document.title;
  const el = {
    badge: $("#rec-badge"),
    time: $("#rec-time"),
    meter: $("#rec-meter"),
    meterBox: $(".meter", panel),
    db: $("#rec-db"),
    msg: $("#rec-msg"),
    auto: $("#rec-auto"),
    autoState: $("#rec-auto-state"),
    buttons: Array.from(panel.querySelectorAll("button[data-action]")),
  };
  let busy = false;
  let unavailable = false;
  let timer = null;

  function fmtElapsed(s) {
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    return [h, m, sec].map((n) => String(n).padStart(2, "0")).join(":");
  }

  function render(info) {
    const status = info.status;
    const state = status && status.state ? status.state : "stopped";
    panel.dataset.state = state;
    let label = STATE_LABELS[state] || "不明な状態（" + state + "）";
    if (status && status.kind && KIND_LABELS[status.kind] && ["recording", "paused", "suspended"].includes(state)) {
      label += "（" + KIND_LABELS[status.kind] + "）";
    }
    el.badge.textContent = label;
    document.body.classList.toggle("is-recording", state === "recording");
    document.body.classList.toggle("is-rec-attention", state === "paused" || state === "suspended");
    document.title = state === "recording" ? "● 録音中 " + baseTitle : baseTitle;

    el.time.textContent = fmtElapsed(status ? status.elapsed_s : 0);
    const db = status && typeof status.level_dbfs === "number" ? status.level_dbfs : null;
    const pct = db === null ? 0 : Math.max(0, Math.min(1, (db - MIN_DB) / -MIN_DB)) * 100;
    el.meter.style.width = pct.toFixed(1) + "%";
    el.meterBox.setAttribute("aria-valuenow", String(db === null ? MIN_DB : Math.round(db)));
    el.db.textContent = db === null ? "" : (db <= MIN_DB ? "-∞" : db.toFixed(0)) + " dB";

    const visible = BUTTONS[state] || ["start"];
    el.buttons.forEach((b) => {
      b.hidden = !visible.includes(b.dataset.action);
      b.disabled = busy || unavailable;
    });

    const autoOn = !!info.auto_enabled;
    if (!busy) el.auto.checked = autoOn;
    el.auto.disabled = unavailable;
    let autoText = autoOn ? "オン" : "オフ";
    if (autoOn && status && status.mode === "auto" && (state === "waiting" || state === "idle")) autoText += "・待機中";
    if (autoOn && status && status.mode === "auto" && state === "recording") autoText += "・録音中";
    el.autoState.textContent = autoText;

    const parts = [];
    if (status && status.device) parts.push(status.device);
    if (info.note) parts.push(info.note);
    else if (status && status.message) parts.push(status.message);
    if (state === "error" && !(status && status.message)) parts.push("録音サービスでエラーが発生しました。");
    el.msg.textContent = parts.join(" — ");
    el.msg.classList.toggle("error", state === "error");
  }

  async function poll() {
    let delay = 500;
    try {
      const res = await fetch("/api/recorder", { headers: { "X-VoiceVault": "1" } });
      const data = await res.json().catch(() => null);
      if (res.ok && data) {
        unavailable = false;
        render(data);
      } else {
        unavailable = true;
        delay = 5000;
        render({ status: null, auto_enabled: false, note: (data && data.detail) || "録音サービスの状態を取得できません。" });
      }
    } catch (e) {
      unavailable = true;
      delay = 3000;
      render({ status: null, auto_enabled: false, note: "サーバーに接続できません。" });
    }
    schedule(delay);
  }

  function schedule(delay) {
    clearTimeout(timer);
    if (!document.hidden) timer = setTimeout(poll, delay);
  }

  panel.addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button[data-action]");
    if (!btn || busy) return;
    const action = btn.dataset.action;
    busy = true;
    el.buttons.forEach((b) => (b.disabled = true));
    try {
      const data = await api("POST", "/api/recorder/" + action, action === "start" ? {} : undefined);
      if (data && data.ok === false) throw new Error(data.error || "録音サービスがこの操作を受け付けませんでした。");
    } catch (e) {
      toast(e.message, "error");
    } finally {
      busy = false;
      clearTimeout(timer);
      poll();
    }
  });

  el.auto.addEventListener("change", async () => {
    const wanted = el.auto.checked;
    busy = true;
    try {
      await api("POST", "/api/recorder/auto", { enabled: wanted });
      toast(wanted ? "自動録音をオンにしました。" : "自動録音をオフにしました。");
    } catch (e) {
      el.auto.checked = !wanted;
      toast(e.message, "error");
    } finally {
      busy = false;
      clearTimeout(timer);
      poll();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearTimeout(timer);
    else poll();
  });
  poll();
})();
