"use strict";
/* Colab usage page (design §15): live balance via POST /api/colab/usage/refresh, stat tiles, chart tooltip.
   Vanilla JS; text goes in with textContent only. */
(function () {
  const root = document.getElementById("colab-usage");
  if (!root || !window.VV) return;
  const { $, api, toast } = window.VV;
  const days = Number(root.dataset.days) || 30;
  const SERIES_CLASS = { L4: "s1", T4: "s2", A100: "s3", "その他": "s4" };

  let summary = null;
  try {
    summary = JSON.parse(($("#cu-data") || {}).textContent || "null");
  } catch (e) {
    summary = null;
  }

  /* ------------------------------------------------------------------ formatting */
  function fmtCu(v) {
    if (v === null || v === undefined) return "—";
    if (v > 0 && v < 0.01) return "0.01 未満";
    return v.toLocaleString("ja-JP", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    const p = (n) => String(n).padStart(2, "0");
    return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }
  function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }
  function totalsSub(t) {
    return (t.yen_label ? t.yen_label + "・" : "") + "VM " + t.vms + " 台・" + t.duration_label;
  }

  /* ------------------------------------------------------------------ tiles */
  function renderTiles(s, usage) {
    const bal = s.balance;
    if (usage && usage.balance !== null && usage.balance !== undefined) {
      setText("t-balance", fmtCu(usage.balance));
      setText("t-balance-at", fmtTime(usage.at) + " に取得");
    } else if (bal && bal.balance !== null && bal.balance !== undefined) {
      setText("t-balance", fmtCu(bal.balance));
      setText("t-balance-at", fmtTime(bal.at) + " 時点の記録");
    } else {
      setText("t-balance", "—");
      setText("t-balance-at", "取得できていません");
    }
    setText("t-month", s.month.cu_label);
    setText("t-month-sub", totalsSub(s.month));
    setText("t-period", s.period.cu_label);
    setText("t-period-sub", totalsSub(s.period));
    setText("t-running", String(s.running.count));
    const src = usage || bal;
    if (src && src.active !== null && src.active !== undefined) {
      setText("t-running-sub", "Colab 側の割り当て " + src.active + " 件・消費 " + (src.rate || 0).toFixed(2) + " CU/時");
    } else {
      setText("t-running-sub", "VoiceVault の記録による台数");
    }
    const list = document.getElementById("t-remaining");
    if (list) {
      list.replaceChildren();
      if (!s.remaining.length) {
        const li = document.createElement("li");
        li.className = "muted small";
        li.textContent = "残高がわかると表示します";
        list.append(li);
      }
      s.remaining.forEach((r) => {
        const li = document.createElement("li");
        const g = document.createElement("span");
        g.className = "cu-gpu";
        g.textContent = r.gpu;
        const note = document.createElement("span");
        note.className = "muted small";
        note.textContent = "（" + r.rate_kind + " " + r.rate_label + "）";
        li.append(g, " " + r.label + " ", note);
        list.append(li);
      });
    }
  }

  /* ------------------------------------------------------------------ refresh */
  const btn = document.getElementById("refresh-btn");
  const tiles = document.getElementById("cu-tiles");
  const msg = document.getElementById("cu-msg");

  function showMessage(text) {
    if (!msg) return;
    msg.textContent = text || "";
    msg.hidden = !text;
  }

  async function refresh(manual) {
    if (btn) btn.disabled = true;
    if (tiles) tiles.classList.add("is-loading"); // keep the previous values while loading
    try {
      const data = await api("POST", "/api/colab/usage/refresh?days=" + days);
      summary = data.summary || summary;
      if (summary) renderTiles(summary, data.ok ? data.usage : null);
      showMessage(data.ok ? "" : data.error && data.error.message);
      if (manual && data.ok) toast("残高を更新しました。");
    } catch (e) {
      showMessage("残高を取得できませんでした: " + e.message);
    } finally {
      if (btn) btn.disabled = false;
      if (tiles) tiles.classList.remove("is-loading");
    }
  }
  if (btn) btn.addEventListener("click", () => refresh(true));
  refresh(false);

  /* ------------------------------------------------------------------ chart tooltip */
  const chart = document.getElementById("cu-chart");
  const tip = document.getElementById("cu-tip");
  if (!chart || !tip || !summary) return;
  const wrap = chart.parentElement;

  function fillTip(day) {
    tip.replaceChildren();
    const date = document.createElement("div");
    date.className = "tip-date";
    date.textContent = day.date;
    const total = document.createElement("div");
    total.className = "tip-total";
    total.textContent = day.total > 0 ? fmtCu(day.total) + " CU" : "使用なし";
    tip.append(date, total);
    summary.series.forEach((name) => {
      const v = day.by_gpu[name];
      if (!v) return;
      const row = document.createElement("div");
      row.className = "tip-row";
      const key = document.createElement("span");
      key.className = "tip-key " + (SERIES_CLASS[name] || "s4");
      const val = document.createElement("b");
      val.textContent = fmtCu(v);
      const label = document.createElement("span");
      label.className = "muted";
      label.textContent = name;
      row.append(key, val, label);
      tip.append(row);
    });
  }

  function show(g) {
    const i = Number(g.dataset.i);
    const day = summary.daily[i];
    if (!day) return;
    chart.querySelectorAll(".cu-day.is-active").forEach((el) => el.classList.remove("is-active"));
    g.classList.add("is-active");
    fillTip(day);
    tip.hidden = false;
    const hit = g.querySelector(".cu-hit");
    const box = hit.getBoundingClientRect();
    const outer = wrap.getBoundingClientRect();
    let left = box.left - outer.left + box.width / 2 - tip.offsetWidth / 2;
    left = Math.max(0, Math.min(left, outer.width - tip.offsetWidth));
    tip.style.left = left + "px";
    tip.style.top = Math.max(0, box.top - outer.top - 4) + "px";
  }
  function hide() {
    tip.hidden = true;
    chart.querySelectorAll(".cu-day.is-active").forEach((el) => el.classList.remove("is-active"));
  }

  chart.querySelectorAll(".cu-day").forEach((g) => {
    g.addEventListener("pointerenter", () => show(g));
    g.addEventListener("focusin", () => show(g));
    g.addEventListener("focusout", hide);
  });
  chart.addEventListener("pointerleave", hide);
})();
