"use strict";
/* Session detail: audio seek (UI-02), speaker rename (UI-04), edit form (UI-03), actions, cut (UI-07),
   job polling. */
(function () {
  const { $, api, toast } = window.VV;
  const root = $("#session");
  const sid = root.dataset.sid;
  const offsetMs = parseInt(root.dataset.offsetMs || "0", 10);
  const player = $("#player");
  const base = "/api/sessions/" + encodeURIComponent(sid);

  async function run(promise, okMessage) {
    try {
      const data = await promise;
      if (okMessage) toast(okMessage);
      return data;
    } catch (e) {
      toast(e.message, "error");
      return null;
    }
  }

  /* ---------------------------------------------------------------- copy summary (times omitted) */
  const copyBtn = $("#summary-copy");
  function copyViaTextarea(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (e) {
      ok = false;
    }
    ta.remove();
    return ok;
  }
  async function copyRich(markdown, html) {
    if (window.ClipboardItem && navigator.clipboard && navigator.clipboard.write) {
      try {
        await navigator.clipboard.write([
          new ClipboardItem({
            "text/plain": new Blob([markdown], { type: "text/plain" }),
            "text/html": new Blob([html], { type: "text/html" }),
          }),
        ]);
        return true;
      } catch (e) {
        /* fall through */
      }
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(markdown);
        return true;
      } catch (e) {
        /* fall through */
      }
    }
    return copyViaTextarea(markdown);
  }
  if (copyBtn) {
    let copyTimer = null;
    copyBtn.addEventListener("click", async () => {
      let data = { markdown: "", html: "" };
      try {
        data = JSON.parse(($("#summary-copy-data") || {}).textContent || "{}");
      } catch (e) {
        /* empty data */
      }
      const ok = await copyRich(data.markdown || "", data.html || "");
      if (!ok) {
        toast("コピーできませんでした。", "error");
        return;
      }
      toast("要約をコピーしました（時刻は省いています）。");
      copyBtn.textContent = "コピーしました";
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => {
        copyBtn.textContent = "コピー";
      }, 2000);
    });
  }

  /* ---------------------------------------------------------------- transcript <-> player */
  const segs = Array.from(document.querySelectorAll("#transcript .seg"));
  const starts = segs.map((s) => parseInt(s.dataset.start, 10));
  const ends = segs.map((s) => parseInt(s.dataset.end, 10));
  let current = -1;

  function seek(seg) {
    if (!player) return;
    player.currentTime = Math.max(0, (parseInt(seg.dataset.start, 10) - offsetMs) / 1000);
    player.play().catch(() => {});
  }
  segs.forEach((seg) => {
    seg.addEventListener("click", (e) => {
      if (window.getSelection().toString()) return; // let the user select text
      seek(seg);
    });
    seg.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        seek(seg);
      }
    });
  });

  function findSegment(ms) {
    // last segment whose start <= ms (starts are ascending)
    let lo = 0;
    let hi = starts.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (starts[mid] <= ms) {
        found = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return found >= 0 && ms < ends[found] + 500 ? found : -1;
  }

  if (player && segs.length) {
    player.addEventListener("timeupdate", () => {
      const idx = findSegment(player.currentTime * 1000 + offsetMs);
      if (idx === current) return;
      if (current >= 0) segs[current].classList.remove("is-current");
      current = idx;
      if (idx >= 0) {
        segs[idx].classList.add("is-current");
        if ($("#follow").checked && !player.paused) segs[idx].scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  }

  /* ---------------------------------------------------------------- speakers */
  /* After a rename, re-fetch the shown summary so its names (and the copy data) follow without a reload. */
  async function refreshSummary() {
    const body = $("#summary-body");
    const version = body && body.dataset.summaryVersion;
    if (!version) return;
    try {
      const d = await api("GET", base + "/summaries/" + encodeURIComponent(version));
      if (!d || typeof d.html !== "string" || typeof d.copy_markdown !== "string" || typeof d.copy_html !== "string") {
        return; // older server: leave the summary as it is
      }
      body.innerHTML = d.html;
      const copyData = $("#summary-copy-data");
      if (copyData) copyData.textContent = JSON.stringify({ markdown: d.copy_markdown, html: d.copy_html });
    } catch (err) {
      console.warn("summary refresh failed", err);
    }
  }

  document.querySelectorAll(".speaker-form").forEach((form) => {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const label = form.dataset.label;
      const name = form.elements.name.value.trim();
      const data = await run(
        api("PUT", base + "/speakers/" + encodeURIComponent(label), { name }),
        "話者名を保存しました。"
      );
      if (!data) return;
      const sp = data.speakers.find((x) => x.label === label);
      if (!sp) return;
      document.querySelectorAll('.spk[data-label="' + CSS.escape(label) + '"]').forEach((n) => {
        n.textContent = sp.name;
      });
      form.elements.name.placeholder = sp.name;
      await refreshSummary();
    });
  });

  /* ---------------------------------------------------------------- edit form */
  const edit = $("#edit-form");
  function syncSpeakerInputs() {
    const mode = edit.elements.speaker_mode.value;
    edit.elements.num_speakers.disabled = mode !== "fixed";
    edit.elements.min_speakers.disabled = mode !== "range";
    edit.elements.max_speakers.disabled = mode !== "range";
  }
  Array.from(edit.elements.speaker_mode).forEach((r) => r.addEventListener("change", syncSpeakerInputs));
  syncSpeakerInputs();

  const LOCAL3 = { transcribe: "local", diarize: "local", summarize: "local" };
  const COLAB3 = { transcribe: "colab", diarize: "colab", summarize: "colab" };
  function locationsFor(choice) {
    if (choice === "default") return {};
    if (choice === "local") return LOCAL3;
    if (choice === "colab") return COLAB3;
    if (choice === "colab-text") return { transcribe: "local", diarize: "local", summarize: "colab" };
    return undefined; // custom: leave as is
  }

  const intOrNull = (v) => (v === "" || v === undefined ? null : parseInt(v, 10));
  edit.addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = edit.elements;
    const mode = f.speaker_mode.value;
    const body = {
      title: f.title.value,
      template: f.template.value,
      diarization_enabled: f.diarization_enabled.checked,
      num_speakers: mode === "fixed" ? intOrNull(f.num_speakers.value) : null,
      min_speakers: mode === "range" ? intOrNull(f.min_speakers.value) : null,
      max_speakers: mode === "range" ? intOrNull(f.max_speakers.value) : null,
      locations: locationsFor(f.location.value),
      allow_external: f.allow_external.checked,
    };
    const data = await run(api("PATCH", base, body));
    if (data) {
      $("#session-title").textContent = data.session.title_display;
      document.title = data.session.title_display + " - VoiceVault";
      const saved = (data.session && data.session.template) || body.template;
      const stale = updateNotice(saved);
      toast(stale ? "保存しました。今の要約に反映するには「要約し直す」を押してください。" : "保存しました。");
    }
  });

  /* ---------------------------------------------------------------- summary template notice */
  const notice = $("#summary-notice");
  let currentTemplate = edit.elements.template.value;

  function templateTitle(name) {
    const opt = Array.from(edit.elements.template.options).find((o) => o.value === name);
    return opt ? opt.textContent : name;
  }

  /* Show the notice when the latest summary was made with another template than ``name``; returns true if so. */
  function updateNotice(name) {
    currentTemplate = name;
    const summaryTemplate = notice ? notice.dataset.summaryTemplate : "";
    const stale = Boolean(summaryTemplate) && summaryTemplate !== name;
    const sel = $("#summarize-form").elements.template;
    if (Array.from(sel.options).some((o) => o.value === name)) sel.value = name;
    if (!notice) return stale;
    notice.hidden = !stale;
    if (stale) {
      $("#notice-old").textContent = templateTitle(summaryTemplate);
      $("#notice-new").textContent = templateTitle(name);
      $("#resummarize-title").textContent = templateTitle(name);
    }
    return stale;
  }

  /* ---------------------------------------------------------------- processing actions */
  const CONFIRM_AUDIO = "この録音の音声を Google Colab に送って処理します。よろしいですか？";
  const CONFIRM_TEXT = "文字起こしの本文を Google Colab に送って要約します。よろしいですか？";

  /* Show the effective locations (as the server resolved them) in the badge, the note and the selects. */
  async function refreshLocations() {
    let session;
    try {
      session = (await api("GET", base)).session;
    } catch (e) {
      return;
    }
    const badge = document.querySelector(".meta .badge[class*='ext-']");
    if (badge) {
      badge.className = "badge ext-" + session.external_scope;
      badge.textContent = session.external_label;
    }
    const eff = session.effective_locations;
    if (eff) {
      const note = $("#effective-locations");
      const labels = JSON.parse(note.dataset.labels || "{}");
      $("#effective-list").textContent = Object.keys(eff)
        .map((k) => (labels[k] || k) + "＝" + eff[k])
        .join("、");
      const all = session.effective_all_label;
      const text = { reprocess: all, diarize: eff.diarize, summarize: eff.summarize };
      Object.keys(text).forEach((k) => {
        const opt = document.querySelector("#" + k + "-form select[name=location] option[value='']");
        if (opt) opt.textContent = "現在の設定（" + text[k] + "）";
      });
    }
    const editLoc = edit.elements.location;
    if (editLoc && Array.from(editLoc.options).some((o) => o.value === session.location_choice)) {
      editLoc.value = session.location_choice;
    }
  }

  /* POST a processing action; ``location`` ("" = keep the current setting) is sent only when chosen. */
  async function action(form, path, body, message, confirmText) {
    return startAction(form.elements.location.value, path, body, message, confirmText);
  }
  async function startAction(location, path, body, message, confirmText) {
    if (location === "colab" && !window.confirm(confirmText)) return;
    if (location) body.location = location;
    const data = await run(api("POST", base + path, body), message);
    if (!data) return;
    root.dataset.active = "true";
    if (location) await refreshLocations();
    showStop(true);
    pollJobs();
  }
  $("#reprocess-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/reprocess", { from_step: e.target.elements.from_step.value }, "再処理を登録しました。", CONFIRM_AUDIO);
  });
  $("#diarize-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/diarize", {}, "話者分離を登録しました。", CONFIRM_AUDIO);
  });
  $("#summarize-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/summarize", { template: e.target.elements.template.value }, "再要約を登録しました。", CONFIRM_TEXT);
  });
  const resummarizeBtn = $("#resummarize-btn");
  if (resummarizeBtn) {
    resummarizeBtn.addEventListener("click", async () => {
      resummarizeBtn.disabled = true;
      try {
        await startAction("", "/summarize", { template: currentTemplate }, "再要約を登録しました。", CONFIRM_TEXT);
      } finally {
        resummarizeBtn.disabled = false;
      }
    });
  }
  /* Stop: cancels this session's running / queued work (the server may wait ~15 s for the runner). */
  const stopBtn = $("#stop-btn");
  function showStop(on) {
    if (stopBtn) stopBtn.hidden = !on;
  }
  stopBtn.addEventListener("click", async () => {
    if (!window.confirm("処理を停止しますか？途中の結果は破棄され、再処理でやり直せます。")) return;
    stopBtn.disabled = true;
    stopBtn.textContent = "停止中…";
    try {
      const data = await run(api("POST", base + "/stop"));
      if (!data) return;
      toast(data.message);
      root.dataset.active = "false"; // show the result here instead of reloading the page
      applyJobs(data);
      if (data.active) pollJobs();
    } finally {
      stopBtn.disabled = false;
      stopBtn.textContent = "停止";
    }
  });
  $("#delete-btn").addEventListener("click", async () => {
    if (!window.confirm("この録音を削除します（音声ファイルも消えます）。元に戻せません。よろしいですか？")) return;
    const data = await run(api("DELETE", base), "削除しました。");
    if (data) window.location.href = "/";
  });

  /* ---------------------------------------------------------------- cut */
  $("#cut-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target.elements;
    const body = { from: f.from.value.trim(), to: f.to.value.trim() };
    if (f.title.value.trim()) body.title = f.title.value.trim();
    const data = await run(api("POST", base + "/cut", body), "切り出しました。");
    if (data) window.location.href = "/sessions/" + encodeURIComponent(data.session_id);
  });

  /* ---------------------------------------------------------------- job progress */
  const jobsList = $("#jobs");
  let pollTimer = null;
  let polling = false;

  function renderJobs(jobs) {
    jobsList.replaceChildren();
    jobs.forEach((j) => {
      const li = document.createElement("li");
      li.dataset.step = j.step;
      li.dataset.state = j.state;
      const name = document.createElement("span");
      name.className = "job-name";
      name.textContent = j.step_label;
      const badge = document.createElement("span");
      badge.className = "badge js-" + j.state;
      badge.textContent = j.state_label;
      const bar = document.createElement("progress");
      bar.max = 100;
      bar.value = Math.round((j.progress || 0) * 100);
      bar.hidden = j.state !== "running";
      const err = document.createElement("span");
      err.className = "job-error";
      err.textContent = j.error || "";
      const loc = document.createElement("span");
      loc.className = "job-loc muted small";
      loc.title = "処理場所";
      loc.textContent = j.location_label || "";
      li.append(name, badge, loc, bar, err);
      jobsList.append(li);
    });
    jobsList.hidden = jobs.length === 0;
    const empty = $("#jobs-empty");
    if (empty) empty.hidden = jobs.length > 0;
  }

  /* Job list, status badge and the stop button from a /jobs (or /stop) response. */
  function applyJobs(data) {
    renderJobs(data.jobs);
    const status = $("#session-status");
    status.textContent = data.status_label;
    status.className = "badge st-" + data.status;
    showStop(Boolean(data.stoppable));
  }

  async function pollJobs() {
    clearTimeout(pollTimer);
    if (polling || document.hidden) return;
    polling = true;
    let again = false;
    try {
      const data = await api("GET", base + "/jobs");
      applyJobs(data);
      const wasActive = root.dataset.active === "true";
      root.dataset.active = data.active ? "true" : "false";
      if (data.active) again = true;
      else if (wasActive) window.location.reload(); // new transcript / summary are ready
    } catch (e) {
      again = true; // transient; keep trying while the page was active
      if (root.dataset.active !== "true") again = false;
    } finally {
      polling = false;
      if (again) pollTimer = setTimeout(pollJobs, 2000);
    }
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && root.dataset.active === "true") pollJobs();
  });
  if (root.dataset.active === "true") pollJobs();
})();
