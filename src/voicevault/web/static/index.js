"use strict";
/* Session list: drag-and-drop / file-picker upload (IN-07; choose files, then template/location, then start) and periodic refresh. */
(function () {
  const { $, toast } = window.VV;
  const zone = $("#dropzone");
  const input = $("#file-input");
  const progress = $("#upload-progress");
  const msg = $("#upload-msg");
  const startBtn = $("#upload-start");
  const cancelBtn = $("#upload-cancel");
  const pendingBox = $("#pending");
  const pendingSummary = $("#pending-summary");
  const pendingList = $("#pending-list");
  const joinRow = $("#upload-join-row");
  const joinHint = $("#upload-join-hint");
  const joinBox = $("#upload-join");
  const CONFIRM_AUDIO = "この録音の音声を Google Colab に送って処理します。よろしいですか？";
  let uploading = false;
  let pending = [];

  /* Step 1: remember the chosen files; nothing is sent until 「取り込んで処理を開始」. */
  function setPending(fileList) {
    if (uploading) return;
    const files = Array.from(fileList || []);
    if (!files.length) return;
    pending = files;
    renderPending();
  }

  function renderPending() {
    pendingList.replaceChildren();
    pending.forEach((f) => {
      const li = document.createElement("li");
      li.textContent = f.name;
      pendingList.append(li);
    });
    pendingBox.hidden = pending.length === 0;
    const multi = pending.length >= 2;
    joinRow.hidden = !multi;
    joinHint.hidden = !multi;
    let summary = "";
    if (multi) {
      summary = pending.length + (joinBox.checked ? " 件のファイルを1つの録音にまとめます。" : " 件のファイルを別々の録音として取り込みます。");
    } else if (pending.length) {
      summary = pending.length + " 件のファイルを選択中。内容を確認して開始してください。";
    }
    pendingSummary.textContent = summary;
    joinBox.disabled = uploading;
    startBtn.disabled = pending.length === 0 || uploading;
    cancelBtn.disabled = pending.length === 0 || uploading;
  }

  function clearPending() {
    pending = [];
    input.value = "";
    renderPending();
  }

  /* Step 2: upload with the chosen title / template / location. */
  function upload() {
    const files = pending.slice();
    if (!files.length || uploading) return;
    const location = $("#upload-location").value;
    if (location === "colab" && !window.confirm(CONFIRM_AUDIO)) return;
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    const title = $("#upload-title").value.trim();
    if (title) form.append("title", title);
    form.append("template", $("#upload-template").value);
    form.append("location", location);
    if (files.length >= 2 && joinBox.checked) form.append("join", "1");

    uploading = true;
    renderPending();
    progress.hidden = false;
    progress.value = 0;
    msg.textContent = files.length + " 件をアップロード中…";
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");
    xhr.setRequestHeader("X-VoiceVault", "1");
    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) progress.value = (e.loaded / e.total) * 100;
    });
    xhr.addEventListener("load", () => {
      uploading = false;
      renderPending();
      progress.hidden = true;
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch (e) {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        const n = data && data.sessions ? data.sessions.length : files.length;
        const errors = data && Array.isArray(data.errors) ? data.errors : [];
        const skipped = data && data.skipped ? data.skipped : 0;
        const joined = data && data.joined ? data.joined : 0;
        const notices = data && Array.isArray(data.notices) ? data.notices : [];
        const parts = [
          joined >= 2
            ? joined + " 件のファイルを1つの録音にまとめて取り込みました。処理を開始します。"
            : n + " 件を取り込みました。" + (n ? "処理を開始します。" : ""),
        ];
        if (skipped) parts.push(skipped + " 件は取り込み済みのためスキップしました。");
        if (errors.length) parts.push("取り込めなかったファイル: " + errors.join(" / "));
        parts.push(...notices);
        msg.textContent = parts.join(" ");
        if (errors.length) toast(errors.join("\n"), "error");
        else if (joined >= 2) toast(joined + " 件のファイルを1つの録音にまとめて取り込みました。");
        else toast(n ? "取り込みました。" : "新しく取り込むファイルはありませんでした。");
        if (notices.length) toast(notices.join("\n"));
        clearPending();
        joinBox.checked = true;
        renderPending();
        $("#upload-title").value = "";
        refresh();
      } else {
        const detail = data && typeof data.detail === "string" ? data.detail : "取り込みに失敗しました（HTTP " + xhr.status + "）。";
        msg.textContent = detail;
        toast(detail, "error");
      }
    });
    xhr.addEventListener("error", () => {
      uploading = false;
      renderPending();
      progress.hidden = true;
      msg.textContent = "アップロードに失敗しました。";
      toast("アップロードに失敗しました。", "error");
    });
    xhr.send(form);
  }

  $("#upload-form").addEventListener("submit", (e) => {
    e.preventDefault();
    upload();
  });
  cancelBtn.addEventListener("click", () => {
    clearPending();
    msg.textContent = "";
  });
  joinBox.addEventListener("change", renderPending);
  input.addEventListener("change", () => setPending(input.files));
  ["dragenter", "dragover"].forEach((t) =>
    zone.addEventListener(t, (e) => {
      e.preventDefault();
      zone.classList.add("over");
    })
  );
  ["dragleave", "drop"].forEach((t) =>
    zone.addEventListener(t, (e) => {
      e.preventDefault();
      zone.classList.remove("over");
    })
  );
  zone.addEventListener("drop", (e) => setPending(e.dataTransfer && e.dataTransfer.files));
  // A file dropped beside the zone must not make the browser navigate away from the page.
  ["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));

  async function refresh() {
    try {
      const res = await fetch("/", { headers: { "X-VoiceVault": "1" } });
      if (!res.ok) return;
      const doc = new DOMParser().parseFromString(await res.text(), "text/html");
      const fresh = doc.querySelector("#session-list");
      const current = $("#session-list");
      if (fresh && current && fresh.innerHTML !== current.innerHTML) current.innerHTML = fresh.innerHTML;
    } catch (e) {
      /* offline: keep what is shown */
    }
  }

  setInterval(() => {
    if (!document.hidden && !uploading) refresh();
  }, 5000);
})();
