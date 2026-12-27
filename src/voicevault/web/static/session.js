"use strict";
/* Session detail: audio seek (UI-02), edit form (UI-03), actions, cut (UI-07), job polling. Speakers (UI-04)
   are in speakers.js. */
(function () {
  const { $, api, toast } = window.VV;
  const { clock, fmtSeconds, setText } = window.VV.queue;
  const root = $("#session");
  const sid = root.dataset.sid;
  const offsetMs = parseInt(root.dataset.offsetMs || "0", 10);
  const player = $("#player");
  const base = "/api/sessions/" + encodeURIComponent(sid);

  /* The queue may have changed: have the header (and this page's queue line) read it again now. */
  function queueChanged() {
    document.dispatchEvent(new CustomEvent("vv:queue-refresh"));
  }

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

  /* ---------------------------------------------------------------- copy summary / transcript (times omitted) */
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
  async function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (e) {
        /* fall through */
      }
    }
    return copyViaTextarea(text);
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
    return copyText(markdown);
  }

  function copySummary() {
    let data = { markdown: "", html: "" };
    try {
      data = JSON.parse(($("#summary-copy-data") || {}).textContent || "{}");
    } catch (e) {
      /* empty data */
    }
    return copyRich(data.markdown || "", data.html || "");
  }

  /* The transcript as shown now, so renamed and merged speakers are right: a line per segment, under the
     speaker's name whenever the speaker changes. */
  function transcriptText() {
    const parts = [];
    let speaker = "";
    document.querySelectorAll("#transcript .seg").forEach((seg) => {
      const text = $(".txt", seg).textContent.trim();
      if (!text) return;
      const tag = $(".spk", seg);
      const name = tag ? tag.textContent : "";
      if (name !== speaker) {
        if (parts.length) parts.push("");
        if (name) parts.push(name);
        speaker = name;
      }
      parts.push(text);
    });
    return parts.join("\n");
  }

  function setupCopy(button, copy, message) {
    if (!button) return;
    let timer = null;
    button.addEventListener("click", async () => {
      if (!(await copy())) {
        toast("コピーできませんでした。", "error");
        return;
      }
      toast(message);
      button.textContent = "コピーしました";
      clearTimeout(timer);
      timer = setTimeout(() => {
        button.textContent = "コピー";
      }, 2000);
    });
  }
  setupCopy($("#summary-copy"), copySummary, "要約をコピーしました（時刻は省いています）。");
  setupCopy($("#transcript-copy"), () => copyText(transcriptText()), "文字起こしをコピーしました（時刻は省いています）。");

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
  let savedCategory = edit.elements.category_id.value;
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
    // Only when changed here: the home page may have set another category since this page was loaded.
    const category = f.category_id.value;
    if (category !== savedCategory) body.category_id = intOrNull(category);
    const data = await run(api("PATCH", base, body));
    if (data) {
      savedCategory = category;
      $("#session-title").textContent = data.session.title_display;
      document.title = data.session.title_display + " - VoiceVault";
      const saved = (data.session && data.session.template) || body.template;
      const stale = updateNotice(saved, memoStale);
      toast(stale ? "保存しました。今の要約に反映するには「要約し直す」を押してください。" : "保存しました。");
    }
  });

  /* ---------------------------------------------------------------- notice: the summary is out of date */
  const notice = $("#summary-notice");
  let currentTemplate = edit.elements.template.value;
  let memoStale = !$("#notice-memo").hidden;

  function templateTitle(name) {
    const opt = Array.from(edit.elements.template.options).find((o) => o.value === name);
    return opt ? opt.textContent : name;
  }

  /* Show the notice when the latest summary was made with another template than ``name`` (returns true if so)
     or with another memo. */
  function updateNotice(name, memoIsStale) {
    currentTemplate = name;
    memoStale = memoIsStale;
    const summaryTemplate = notice ? notice.dataset.summaryTemplate : "";
    const stale = Boolean(summaryTemplate) && summaryTemplate !== name;
    const sel = $("#summarize-form").elements.template;
    if (Array.from(sel.options).some((o) => o.value === name)) sel.value = name;
    if (!notice) return stale;
    notice.hidden = !stale && !memoStale;
    $("#notice-template").hidden = !stale;
    $("#notice-memo").hidden = !memoStale;
    if (stale) {
      $("#notice-old").textContent = templateTitle(summaryTemplate);
      $("#notice-new").textContent = templateTitle(name);
    }
    $("#resummarize-title").textContent = templateTitle(name);
    return stale;
  }

  /* ---------------------------------------------------------------- memo (design §22) */
  const memoSave = $("#memo-save");
  let savedMemo = window.VV.memo.normalize($("#memo-text").defaultValue);
  let savingMemo = false;
  let leaving = false; // the recording was deleted: nothing to keep any more
  let memo = null;
  memo = window.VV.memo.attach($("#memo"), showMemoState); // already calls showMemoState once

  function memoDirty() {
    return !leaving && window.VV.memo.normalize($("#memo-text").value) !== savedMemo;
  }
  function showMemoState() {
    const dirty = memoDirty();
    $("#memo-dirty").hidden = !dirty;
    memoSave.disabled = !dirty || savingMemo || (memo !== null && memo.tooLong());
  }

  /* What the saved memo is good for now, for the toast. */
  function memoMessage() {
    const step = document.querySelector('#jobs li[data-step="summarize"]');
    const state = step ? step.dataset.state : "";
    if (root.dataset.active === "true" && state === "running") {
      return "メモを保存しました。作成中の要約には反映されないことがあります。";
    }
    if (root.dataset.active === "true" && (state === "pending" || state === "waiting_colab")) {
      return "メモを保存しました。これから作る要約に反映します。";
    }
    if (memoStale) return "メモを保存しました。今の要約に反映するには「要約し直す」を押してください。";
    if (!$("#summary-body") && savedMemo) return "メモを保存しました。要約を作るときに使います。";
    return "メモを保存しました。";
  }

  async function saveMemo() {
    if (savingMemo) return false;
    if (memo.tooLong()) {
      memo.focus();
      toast("メモが長すぎます。短くしてください。", "error");
      return false;
    }
    const text = memo.value();
    savingMemo = true;
    showMemoState();
    const data = await run(api("PATCH", base, { memo: text || null }));
    savingMemo = false;
    if (data) {
      savedMemo = text; // typing may have gone on: that part is still unsaved
      updateNotice(currentTemplate, Boolean(data.memo_stale));
      toast(memoMessage());
    }
    showMemoState();
    return Boolean(data);
  }

  $("#memo-form").addEventListener("submit", (e) => {
    e.preventDefault();
    if (memoDirty()) saveMemo();
  });

  /* Before work that makes a summary: it would use the saved memo, not the one on the screen. */
  async function memoReady() {
    if (!memoDirty()) return true;
    if (!window.confirm("保存していないメモがあります。メモを保存してから始めますか？")) return false;
    return saveMemo();
  }

  window.addEventListener("beforeunload", (e) => {
    if (!memoDirty()) return;
    e.preventDefault();
    e.returnValue = "";
  });

  /* New results: load the page again, unless that would throw away an unsaved memo. */
  function showResults() {
    if (!memoDirty()) {
      window.location.reload();
      return;
    }
    $("#results-notice").hidden = false;
    toast("新しい結果があります。メモを保存してから更新してください。");
  }
  $("#results-reload").addEventListener("click", () => window.location.reload());

  /* ---------------------------------------------------------------- processing actions */
  const CONFIRM_AUDIO = "この録音の音声とメモを Google Colab に送って処理します。よろしいですか？";
  const CONFIRM_TEXT = "文字起こしの本文とメモを Google Colab に送って要約します。よろしいですか？";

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
    if (!(await memoReady())) return; // every action ends with a summary
    if (location === "colab" && !window.confirm(confirmText)) return;
    if (location) body.location = location;
    const data = await run(api("POST", base + path, body));
    if (!data) return;
    root.dataset.active = "true";
    reloadWhenDone = true;
    showStop(true);
    queueChanged();
    let state = null;
    try {
      state = await api("GET", base + "/jobs");
      applyJobs(state);
    } catch (e) {
      /* registered all the same; the polling below catches up */
    }
    toast(message + nextLabel(state && state.queue) + "。");
    if (location) await refreshLocations();
    pollJobs();
  }

  /* What happens next to a recording that was just queued, for the toast. */
  function nextLabel(item) {
    if (!item) return "";
    if (item.state === "running") return "（処理を始めました）";
    const why = item.blocked ? "：" + item.reason_label : "";
    return "（待ち " + item.position + " 番目" + why + "）";
  }
  $("#reprocess-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/reprocess", { from_step: e.target.elements.from_step.value }, "再処理を登録しました", CONFIRM_AUDIO);
  });
  $("#diarize-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/diarize", {}, "話者分離を登録しました", CONFIRM_AUDIO);
  });
  $("#summarize-form").addEventListener("submit", (e) => {
    e.preventDefault();
    action(e.target, "/summarize", { template: e.target.elements.template.value }, "再要約を登録しました", CONFIRM_TEXT);
  });
  const resummarizeBtn = $("#resummarize-btn");
  if (resummarizeBtn) {
    resummarizeBtn.addEventListener("click", async () => {
      resummarizeBtn.disabled = true;
      try {
        await startAction("", "/summarize", { template: currentTemplate }, "再要約を登録しました", CONFIRM_TEXT);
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
      reloadWhenDone = false;
      applyJobs(data);
      queueChanged();
      if (data.active) pollJobs();
    } finally {
      stopBtn.disabled = false;
      stopBtn.textContent = "停止";
    }
  });
  $("#delete-btn").addEventListener("click", async () => {
    if (!window.confirm("この録音を削除します（音声ファイルも消えます）。元に戻せません。よろしいですか？")) return;
    const data = await run(api("DELETE", base), "削除しました。");
    if (!data) return;
    leaving = true;
    window.location.href = "/";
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

  // The page is loaded again when new results are ready. Only rewriting the export changes nothing here.
  let reloadWhenDone = root.dataset.active === "true" && root.dataset.queueKind !== "refresh";

  function makeJob(step) {
    const li = document.createElement("li");
    li.dataset.step = step;
    const span = (className) => {
      const s = document.createElement("span");
      s.className = className;
      return s;
    };
    const loc = span("job-loc muted small");
    loc.title = "処理場所";
    const bar = document.createElement("progress");
    bar.max = 100;
    li.append(span("job-name"), span("badge"), loc, bar, span("job-time muted small"), span("job-error"));
    return li;
  }

  /* ``interrupted``: a "running" row left by a runner that is gone; nothing works on it. */
  function updateJob(li, j, interrupted) {
    const broken = interrupted && j.state === "running";
    const running = j.state === "running" && !broken;
    li.dataset.state = j.state;
    setText($(".job-name", li), j.step_label);
    const badge = $(".badge", li);
    badge.className = "badge js-" + (broken ? "interrupted" : j.state);
    setText(badge, broken ? "中断" : j.state_label);
    setText($(".job-loc", li), j.location_label || "");
    const bar = $("progress", li);
    bar.value = Math.round((j.progress || 0) * 100);
    bar.hidden = !running;
    const time = $(".job-time", li);
    clock(time, running ? j.elapsed_s : null, "経過 ");
    if (j.state === "done" && typeof j.elapsed_s === "number") setText(time, "所要 " + fmtSeconds(j.elapsed_s));
    setText($(".job-error", li), j.error || "");
  }

  function renderJobs(jobs, interrupted) {
    const items = Array.from(jobsList.children);
    if (items.map((li) => li.dataset.step).join() !== jobs.map((j) => j.step).join()) {
      jobsList.replaceChildren(...jobs.map((j) => makeJob(j.step)));
    }
    jobs.forEach((j, i) => updateJob(jobsList.children[i], j, interrupted));
    jobsList.hidden = jobs.length === 0;
    const empty = $("#jobs-empty");
    if (empty) empty.hidden = jobs.length > 0;
  }

  /* 「再処理中（要約から）1/2：要約」 / 「待ち 2 番目：…」; hidden when the recording is not in the queue. */
  function renderQueue(item) {
    const line = $("#session-queue");
    line.hidden = !item;
    line.dataset.state = item ? item.state : "";
    setText($("#session-queue-line"), item ? item.status_line : "");
    clock($("#session-queue-time"), item ? item.elapsed_s : null, "経過 ");
  }

  /* Job list, queue line, status badge and the stop button from a /jobs (or /stop) response. */
  function applyJobs(data) {
    const item = data.queue || null;
    if (data.active && item && item.kind !== "refresh") reloadWhenDone = true;
    renderJobs(data.jobs, Boolean(item) && item.reason === "interrupted");
    renderQueue(item);
    const status = $("#session-status");
    setText(status, data.display_label);
    status.className = "badge st-" + data.display_status;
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
      else if (wasActive) {
        if (reloadWhenDone) showResults(); // new transcript / summary are ready
        else queueChanged();
      }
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
  /* While this page does not poll: follow work that started elsewhere (a retry, another window, a rename). */
  document.addEventListener("vv:queue", (e) => {
    if (root.dataset.active === "true") return;
    const listed = [e.detail.running, ...e.detail.waiting].some((i) => i && i.session_id === sid);
    if (listed || !$("#session-queue").hidden) pollJobs();
  });
  if (root.dataset.active === "true") pollJobs();
})();
