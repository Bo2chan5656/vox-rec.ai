"use strict";
/* Speakers of a recording (UI-04, design §21): rename, merge by drag and drop (or by the select), and split
   again. The server's answer updates the speakers, the transcript and the summary in place, so the playback
   position, the scroll position and names being typed are kept. */
(function () {
  const { $, api, toast } = window.VV;
  const list = $("#speakers");
  if (!list) return;

  const COLORS = 6; // .spk-0 ... .spk-5, as in session.html
  const MIME = "application/x-voicevault-speaker"; // private: nothing else accepts the drop as text
  const base = "/api/sessions/" + encodeURIComponent($("#session").dataset.sid);
  const speakerUrl = (label) => base + "/speakers/" + encodeURIComponent(label);
  const mergedBox = $("#merged-speakers");
  const blankRow = list.children[0].cloneNode(true);

  // The state shown, in the server's order (which gives the numbers and the colors).
  let speakers = Array.from(list.children).map((li) => ({
    label: li.dataset.label,
    name: li.dataset.name,
    display_name: li.dataset.displayName || null,
  }));
  let merged = Array.from(mergedBox.querySelectorAll("li")).map((li) => ({
    label: li.dataset.label,
    into: li.dataset.into,
    name: $(".merged-name", li).textContent,
    into_name: $(".merged-into", li).textContent,
  }));

  const speaker = (label) => speakers.find((s) => s.label === label);
  const row = (label) => Array.from(list.children).find((li) => li.dataset.label === label);

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  /* The name both have after a merge: the target's, else the source's, else its number without the source. */
  function resultName(source, target) {
    const kept = speaker(target).display_name || speaker(source).display_name;
    if (kept) return kept;
    return "話者" + (speakers.filter((s) => s.label !== source).findIndex((s) => s.label === target) + 1);
  }
  const resultText = (source, target) => "『" + resultName(source, target) + "』に統合";

  /* ---------------------------------------------------------------- rendering */
  function makeGrip() {
    const grip = make("span", "speaker-grip", "⠿");
    grip.draggable = true;
    grip.title = "つまんで、同じ人の上に重ねると統合します";
    grip.setAttribute("aria-hidden", "true"); // the select does the same without a mouse
    return grip;
  }

  function makeMergeControl() {
    const box = make("span", "speaker-merge");
    const button = make("button", "btn small-btn");
    button.type = "button";
    button.hidden = true;
    box.append(make("select"), button);
    return box;
  }

  function showMergeButton(li) {
    const target = $(".speaker-merge select", li).value;
    const button = $(".speaker-merge button", li);
    button.hidden = !target;
    button.textContent = target ? resultText(li.dataset.label, target) : "";
    button.title = button.textContent;
  }

  /* Handle and select: only while there is somebody to merge with. */
  function updateTools(li, sp) {
    let grip = $(".speaker-grip", li);
    let box = $(".speaker-merge", li);
    if (speakers.length < 2) {
      if (grip) grip.remove();
      if (box) box.remove();
      return;
    }
    if (!grip) li.prepend((grip = makeGrip()));
    if (!box) li.append((box = makeMergeControl()));
    const select = $("select", box);
    const chosen = select.value;
    select.setAttribute("aria-label", sp.name + " の統合先を選ぶ");
    select.replaceChildren(
      new Option("統合先を選ぶ", ""),
      ...speakers.filter((s) => s.label !== sp.label).map((s) => new Option(s.name, s.label))
    );
    select.value = speaker(chosen) ? chosen : "";
    showMergeButton(li);
  }

  function updateRow(li, sp, index) {
    const form = $(".speaker-form", li);
    const input = form.elements.name;
    const typed = input.value;
    const name = sp.display_name || "";
    const untouched = typed.trim() === li.dataset.displayName || typed.trim() === name;
    li.dataset.label = form.dataset.label = sp.label;
    li.dataset.name = sp.name;
    li.dataset.displayName = name;
    input.defaultValue = name;
    input.value = untouched ? name : typed; // a name not saved yet stays
    input.placeholder = sp.name;
    input.setAttribute("aria-label", sp.name + " の名前");
    $(".swatch", li).className = "swatch spk-" + (index % COLORS);
    updateTools(li, sp);
  }

  function newRow() {
    const li = blankRow.cloneNode(true);
    li.dataset.displayName = "";
    $(".speaker-form", li).elements.name.value = "";
    return li;
  }

  function renderSpeakers() {
    const rows = new Map(Array.from(list.children).map((li) => [li.dataset.label, li]));
    rows.forEach((li, label) => {
      if (!speaker(label)) li.remove();
    });
    speakers.forEach((sp, i) => {
      const li = rows.get(sp.label) || newRow();
      // The order never changes, so only new rows are inserted (moving a row would lose its focus).
      if (list.children[i] !== li) list.insertBefore(li, list.children[i] || null);
      updateRow(li, sp, i);
    });
    $("#speakers-help").hidden = speakers.length < 2;
  }

  function renderMerged() {
    $("ul", mergedBox).replaceChildren(
      ...merged.map((m) => {
        const li = make("li");
        li.dataset.label = m.label;
        li.dataset.into = m.into;
        const button = make("button", "btn small-btn", "分ける");
        button.type = "button";
        button.setAttribute("aria-label", "分ける（" + m.name + "）");
        li.append(make("span", "merged-name", m.name), " → ", make("span", "merged-into", m.into_name), " ", button);
        return li;
      })
    );
    mergedBox.hidden = merged.length === 0;
  }

  /* Names and colors in the transcript. ``labels``: the speaker of every segment, or null to keep them.
     Returns false if the page shows other segments than the server has. */
  function renderTranscript(labels) {
    const segs = Array.from(document.querySelectorAll("#transcript .seg"));
    if (labels && labels.length !== segs.length) return false;
    const known = new Map(speakers.map((s, i) => [s.label, { name: s.name, index: i }]));
    const unknown = { name: "話者" + (speakers.length + 1), index: speakers.length }; // like segment_dict()
    segs.forEach((seg, i) => {
      let tag = $(".spk", seg);
      const label = labels ? labels[i] : tag && tag.dataset.label;
      if (!label) {
        if (tag) tag.remove();
        return;
      }
      if (!tag) {
        tag = make("span");
        $(".ts", seg).after(tag);
      }
      const { name, index } = known.get(label) || unknown;
      tag.dataset.label = label;
      tag.className = "spk spk-" + (index % COLORS);
      if (tag.textContent !== name) tag.textContent = name;
    });
    return true;
  }

  /* Re-fetch the shown summary so its names (and the copy data) follow without a reload. */
  let summaryRequest = 0;
  async function refreshSummary() {
    const body = $("#summary-body");
    const version = body && body.dataset.summaryVersion;
    if (!version) return;
    const request = ++summaryRequest;
    try {
      const d = await api("GET", base + "/summaries/" + encodeURIComponent(version));
      if (request !== summaryRequest) return; // the names changed again meanwhile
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

  /* Show a server answer; false if the transcript on the page is out of date. */
  function show(data) {
    speakers = data.speakers;
    merged = data.merged;
    renderSpeakers();
    renderMerged();
    return renderTranscript(data.segment_speakers);
  }

  /* ---------------------------------------------------------------- changes */
  /* One change at a time: an answer never overwrites a later one. */
  let last = Promise.resolve();
  function inTurn(change) {
    last = last.then(async () => {
      list.setAttribute("aria-busy", "true");
      try {
        await change();
      } catch (e) {
        await failed(e);
      } finally {
        list.removeAttribute("aria-busy");
      }
    });
    return last;
  }

  async function failed(error) {
    toast(error.message, "error");
    if (error.status !== 404) return;
    // Another window changed the speakers: show what there is now.
    try {
      const d = await api("GET", base);
      show({ speakers: d.speakers, merged: d.merged, segment_speakers: d.segments.map((s) => s.speaker) });
      refreshSummary();
    } catch (e) {
      /* the recording is gone or the server is down: the message above stays */
    }
  }

  function changed(message, data) {
    const current = show(data);
    toast(message() + (current ? "" : " 文字起こしが新しくなっています。画面を読み込み直してください。"));
    const hint = $("#merge-hint");
    if (hint) hint.hidden = false;
    document.dispatchEvent(new CustomEvent("vv:queue-refresh")); // the export is written again
    refreshSummary();
  }

  /* Where to go when the focused control has disappeared with its row. */
  function moveFocus(wasInside, element) {
    const lost = !document.activeElement || document.activeElement === document.body;
    if (wasInside && lost && element) element.focus({ preventScroll: true });
  }

  function merge(source, target) {
    return inTurn(async () => {
      if (!speaker(source) || !speaker(target) || source === target) return; // e.g. a second click
      const from = speaker(source).name;
      const into = speaker(target).name;
      const data = await api("POST", speakerUrl(source) + "/merge", { into: target });
      const focused = list.contains(document.activeElement);
      changed(() => {
        const name = speaker(target).name;
        return from + " を " + into + " に統合しました。" + (name === into ? "" : "名前は「" + name + "」になりました。");
      }, data);
      const item = Array.from(mergedBox.querySelectorAll("li")).find((li) => li.dataset.label === source);
      moveFocus(focused, item && $("button", item));
    });
  }

  function unmerge(label) {
    return inTurn(async () => {
      if (!merged.some((m) => m.label === label)) return;
      const data = await api("DELETE", speakerUrl(label) + "/merge");
      const focused = mergedBox.contains(document.activeElement);
      changed(() => speaker(label).name + " を分けました。", data);
      moveFocus(focused, $(".speaker-merge select", row(label)));
    });
  }

  function rename(form) {
    const label = form.dataset.label;
    const name = form.elements.name.value.trim();
    return inTurn(async () => {
      const data = await api("PUT", speakerUrl(label), { name });
      toast("話者名を保存しました。");
      speakers = data.speakers;
      merged = merged.map((m) => ({ ...m, into_name: (speaker(m.into) || { name: m.into_name }).name }));
      renderSpeakers();
      renderMerged();
      renderTranscript(null);
      document.dispatchEvent(new CustomEvent("vv:queue-refresh")); // the export is written again
      refreshSummary();
    });
  }

  list.addEventListener("submit", (e) => {
    e.preventDefault();
    rename(e.target);
  });
  list.addEventListener("change", (e) => {
    if (e.target.matches(".speaker-merge select")) showMergeButton(e.target.closest(".speaker"));
  });
  list.addEventListener("click", (e) => {
    const button = e.target.closest(".speaker-merge button");
    if (!button) return;
    const li = button.closest(".speaker");
    merge(li.dataset.label, $(".speaker-merge select", li).value);
  });
  mergedBox.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (button) unmerge(button.closest("li").dataset.label);
  });

  /* ---------------------------------------------------------------- drag and drop */
  let dragged = null; // label; the data itself cannot be read before the drop
  let over = null; // the row under the pointer

  function setOver(li) {
    if (over === li) return;
    if (over) {
      over.classList.remove("is-target");
      const old = $(".speaker-drop", over);
      if (old) old.remove();
    }
    over = li;
    if (!li) return;
    li.classList.add("is-target");
    const cover = make("div", "speaker-drop");
    cover.append(make("span", "", resultText(dragged, li.dataset.label)));
    li.append(cover);
  }

  function endDrag() {
    setOver(null);
    list.querySelectorAll(".is-source").forEach((li) => li.classList.remove("is-source"));
    dragged = null;
  }

  /* The row a drop would merge into; null outside, on the dragged speaker itself or for any other drag. */
  function targetOf(e) {
    if (!dragged || !speaker(dragged)) return null;
    const el = e.target.nodeType === Node.ELEMENT_NODE ? e.target : e.target.parentElement;
    const li = el && el.closest(".speaker");
    return li && li.dataset.label !== dragged ? li : null;
  }

  list.addEventListener("dragstart", (e) => {
    const grip = e.target.closest && e.target.closest(".speaker-grip");
    if (!grip) return; // selected text dragged out of a name
    const li = grip.closest(".speaker");
    const box = li.getBoundingClientRect();
    dragged = li.dataset.label;
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData(MIME, dragged);
    e.dataTransfer.setDragImage(li, e.clientX - box.left, e.clientY - box.top);
    requestAnimationFrame(() => {
      if (dragged === li.dataset.label) li.classList.add("is-source"); // after the drag image is taken
    });
  });
  list.addEventListener("dragover", (e) => {
    const li = targetOf(e);
    if (li) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
    }
    setOver(li);
  });
  list.addEventListener("dragleave", (e) => {
    if (!list.contains(e.relatedTarget)) setOver(null);
  });
  list.addEventListener("drop", (e) => {
    if (!dragged) return;
    e.preventDefault(); // never into a name field
    const source = dragged;
    const li = targetOf(e);
    endDrag();
    if (li) merge(source, li.dataset.label);
  });
  document.addEventListener("dragend", endDrag); // also after Escape and drops elsewhere

  renderSpeakers();
})();
