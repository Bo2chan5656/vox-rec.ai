"use strict";
/* Home page: drag-and-drop / file-picker upload (IN-07; choose files, then template/category/location, then start)
   with an optional memo (design §22) and a trimmed range per file (design §23),
   and the 「過去の要約」 list (design §19): filters, categories and periodic refresh. */
(function () {
  const { $, api, toast } = window.VV;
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
  const CONFIRM_AUDIO = "この録音の音声とメモを Google Colab に送って処理します。よろしいですか？";
  const uploadCategory = $("#upload-category");
  let uploading = false;
  let pending = []; // {file, editor}, in the order of the list
  const memoBox = $("#upload-memo-box");
  const memoState = $("#upload-memo-state");
  const memo = window.VV.memo.attach($("#upload-memo"), showMemoState);
  let categoryChosen = false; // the user picked the upload category: do not follow the filter any more

  /* A closed memo box must not hide that there is a memo. */
  function showMemoState() {
    memoState.textContent = $("#upload-memo-text").value.trim() ? "：入力あり" : "";
  }

  /* Step 1: remember the chosen files; nothing is sent until 「取り込んで処理を開始」. */
  function setPending(fileList) {
    if (uploading) return;
    const files = Array.from(fileList || []);
    if (!files.length) return;
    dropPending();
    pending = files.map((file) => {
      const li = document.createElement("li");
      li.className = "pending-file";
      pendingList.append(li);
      return { file, editor: window.VV.trim.attach(file, li) };
    });
    renderPending();
  }

  function dropPending() {
    pending.forEach((p) => p.editor.destroy());
    pending = [];
    pendingList.replaceChildren();
  }

  function renderPending() {
    pending.forEach((p) => p.editor.setDisabled(uploading));
    memo.setDisabled(uploading);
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
    dropPending();
    input.value = "";
    renderPending();
  }

  /* Step 2: upload with the chosen title / template / location / memo and the trimmed ranges. */
  function upload() {
    const files = pending.map((p) => p.file);
    if (!files.length || uploading) return;
    if (pending.some((p) => !p.editor.check())) {
      toast("トリミングの時刻を直してください。", "error");
      return;
    }
    if (memo.tooLong()) {
      memoBox.open = true;
      memo.focus();
      toast("メモが長すぎます。短くしてください。", "error");
      return;
    }
    const location = $("#upload-location").value;
    if (location === "colab" && !window.confirm(CONFIRM_AUDIO)) return;
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    const title = $("#upload-title").value.trim();
    if (title) form.append("title", title);
    form.append("template", $("#upload-template").value);
    form.append("location", location);
    if (uploadCategory.value) form.append("category", uploadCategory.value);
    if (files.length >= 2 && joinBox.checked) form.append("join", "1");
    if (memo.value()) form.append("memo", memo.value());
    // ``index`` is the position in ``files``; files used as a whole are left out.
    const trims = pending.map((p, index) => ({ index, ...p.editor.trim() })).filter((t) => "start_ms" in t);
    if (trims.length) form.append("trims", JSON.stringify(trims));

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
    xhr.upload.addEventListener("load", () => {
      progress.removeAttribute("value"); // everything is sent; the server cuts and copies the files now
      msg.textContent = "取り込んでいます…";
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
        if (n) {
          memo.clear(); // kept when nothing was imported: it is not stored anywhere yet
          memoBox.open = false;
        }
        categoryChosen = false;
        refresh({ force: true });
        document.dispatchEvent(new CustomEvent("vv:queue-refresh")); // show the new work in the header at once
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

  uploadCategory.addEventListener("change", () => {
    categoryChosen = true;
  });

  /* ================================================================ past summaries (design §19) */
  const STORE_KEY = "vv.library";
  const DEBOUNCE_MS = 300;
  const card = $("#session-list-card");
  const list = $("#session-list");
  const filterForm = $("#library-filter");
  const statusSelect = filterForm.elements.status;
  const sortSelect = filterForm.elements.sort;
  const search = filterForm.elements.q;
  const manager = $("#category-manager");
  const categoryList = $("#category-list");
  const addForm = $("#category-add");

  let seq = 0; // only the response to the newest request is applied
  let controller = null;
  let fetching = false;
  let writes = 0; // our requests that change data and have not finished
  let writeChain = Promise.resolve();
  let debounce = null;

  /* The query the server actually used (invalid values and deleted categories are dropped there). */
  function effective(doc) {
    const d = doc.querySelector("#library-summary .library-count").dataset;
    return { category: d.category, status: d.status, sort: d.sort };
  }

  const state = Object.assign({ q: search.value }, effective(document));

  function urlFor(s) {
    const params = new URLSearchParams();
    if (s.category) params.set("category", s.category);
    if (s.status) params.set("status", s.status);
    if (s.q) params.set("q", s.q);
    if (s.sort && s.sort !== "new") params.set("sort", s.sort);
    const query = params.toString();
    return query ? "/?" + query : "/";
  }

  function showUrl() {
    window.history.replaceState(window.history.state, "", urlFor(state) + window.location.hash);
  }

  function loadStored() {
    try {
      const v = JSON.parse(window.localStorage.getItem(STORE_KEY) || "null");
      if (!v || typeof v !== "object") return null;
      const text = (x, fallback) => (typeof x === "string" && x ? x : fallback);
      return { category: text(v.category, ""), status: text(v.status, ""), sort: text(v.sort, "new") };
    } catch (e) {
      return null;
    }
  }

  function save() {
    try {
      const value = { category: state.category, status: state.status, sort: state.sort };
      window.localStorage.setItem(STORE_KEY, JSON.stringify(value));
    } catch (e) {
      /* storage disabled: the filters are just not remembered */
    }
  }

  function forget() {
    try {
      window.localStorage.removeItem(STORE_KEY);
    } catch (e) {
      /* storage disabled */
    }
  }

  function syncControls() {
    statusSelect.value = state.status;
    sortSelect.value = state.sort;
    const hidden = filterForm.elements.category;
    hidden.value = state.category;
    hidden.disabled = !state.category;
    if (document.activeElement !== search) search.value = state.q;
  }

  /* ---------------------------------------------------------------- swapping server-rendered parts */
  /* What identifies the focused control inside ``box``, to find it again after the HTML was replaced. */
  function focusKey(box) {
    const el = document.activeElement;
    if (!el || !box.contains(el)) return null;
    const chip = el.closest("a.cat-chip");
    if (chip) return 'a.cat-chip[data-category="' + CSS.escape(chip.dataset.category) + '"]';
    const item = el.closest(".cat-edit");
    if (item && el.dataset.role) {
      return '.cat-edit[data-cat-id="' + CSS.escape(item.dataset.catId) + '"] [data-role="' + el.dataset.role + '"]';
    }
    const row = el.closest("tr[data-sid]");
    if (row) return 'tr[data-sid="' + CSS.escape(row.dataset.sid) + '"] ' + (el.matches("select") ? "select" : "a");
    return "";
  }

  function swap(doc, selector) {
    const fresh = doc.querySelector(selector);
    const current = $(selector);
    if (!fresh || !current || fresh.innerHTML === current.innerHTML) return;
    const key = focusKey(current);
    current.innerHTML = fresh.innerHTML;
    if (key === null) return;
    let target = key ? current.querySelector(key) : null;
    if (target && target.disabled) {
      // e.g. 「↑」 of the category that is first now: keep the focus on the same category.
      target = target.parentElement.querySelector("button:not([disabled])");
    }
    if (target) target.focus();
    else if (current === list) list.focus({ preventScroll: true });
    else if (current === categoryList) addForm.elements.name.focus({ preventScroll: true });
  }

  const optionsOf = (select) => JSON.stringify(Array.from(select.options, (o) => [o.value, o.textContent]));

  function syncUploadCategory(doc) {
    const fresh = doc.querySelector("#upload-category");
    if (!fresh || document.activeElement === uploadCategory) return;
    const chosen = uploadCategory.value;
    const preselected = fresh.value;
    if (optionsOf(fresh) !== optionsOf(uploadCategory)) uploadCategory.innerHTML = fresh.innerHTML;
    const wanted = categoryChosen ? chosen : preselected;
    uploadCategory.value = Array.from(uploadCategory.options).some((o) => o.value === wanted) ? wanted : "";
  }

  const focusedField = (box) => box.contains(document.activeElement) && document.activeElement.matches("select, input");

  function apply(doc, force) {
    const used = effective(doc);
    if (used.category !== state.category || used.status !== state.status || used.sort !== state.sort) {
      Object.assign(state, used); // e.g. the filtered category was deleted
      showUrl();
      syncControls();
    }
    swap(doc, "#library-chips");
    swap(doc, "#library-summary");
    swap(doc, "#category-hint");
    // Never replace a control the user is working with, unless their own action asks for it (force "all").
    if (force === "all" || !focusedField(categoryList)) swap(doc, "#category-list");
    if (force === "all" || !focusedField(list)) swap(doc, "#session-list");
    syncUploadCategory(doc);
    const total = doc.querySelector("#library-summary .library-count").dataset.total;
    $("#upload-form").classList.toggle("upload-compact", total !== "0");
  }

  /* Fetch the page for the current filters. ``force``: after something the user did (true, or "all" to
     also replace controls that have the focus). Without it a running request is not interrupted. */
  async function refresh(options) {
    const force = (options && options.force) || false;
    if (!force && (fetching || writes > 0)) return;
    if (controller) controller.abort();
    controller = new AbortController();
    const mine = ++seq;
    fetching = true;
    try {
      const res = await fetch(urlFor(state), { headers: { "X-VoiceVault": "1" }, signal: controller.signal });
      if (!res.ok) return;
      const text = await res.text();
      if (mine !== seq) return;
      apply(new DOMParser().parseFromString(text, "text/html"), force);
    } catch (e) {
      /* offline or superseded: keep what is shown */
    } finally {
      if (mine === seq) fetching = false;
    }
  }

  /* ---------------------------------------------------------------- filters */
  function changeState(patch) {
    if (debounce !== null) {
      // a search typed just before: apply it together with this change
      clearTimeout(debounce);
      debounce = null;
      state.q = search.value.trim();
    }
    Object.assign(state, patch);
    showUrl();
    save();
    syncControls();
    refresh({ force: "all" });
  }

  function scheduleSearch() {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      debounce = null;
      changeState({ q: search.value.trim() });
    }, DEBOUNCE_MS);
  }

  search.addEventListener("input", (e) => {
    if (!e.isComposing) scheduleSearch(); // wait for the Japanese input method to finish
  });
  search.addEventListener("compositionend", scheduleSearch);
  statusSelect.addEventListener("change", () => changeState({ status: statusSelect.value }));
  sortSelect.addEventListener("change", () => changeState({ sort: sortSelect.value }));
  filterForm.addEventListener("submit", (e) => {
    e.preventDefault();
    changeState({ q: search.value.trim() });
  });

  card.addEventListener("click", (e) => {
    const link = e.target.closest("a.cat-chip, a.library-clear");
    if (!link || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    if (link.classList.contains("cat-chip")) {
      changeState({ category: link.dataset.category });
      return;
    }
    clearTimeout(debounce);
    debounce = null;
    search.value = "";
    forget();
    changeState({ category: "", status: "", q: "" });
  });

  /* ---------------------------------------------------------------- changes (one after another) */
  function write(method, url, body) {
    writes += 1;
    seq += 1; // a page requested before this change would show the old state
    if (controller) controller.abort();
    fetching = false;
    const result = writeChain.then(() => api(method, url, body));
    writeChain = result.catch(() => {});
    return result.finally(() => {
      writes -= 1;
    });
  }

  list.addEventListener("change", async (e) => {
    const select = e.target.closest("select.row-category");
    if (!select) return;
    const value = select.value;
    const option = select.options[select.selectedIndex];
    const name = option.textContent;
    const previous = Array.from(select.options).find((o) => o.defaultSelected);
    try {
      await write("PATCH", "/api/sessions/" + encodeURIComponent(select.dataset.sid), {
        category_id: value ? Number(value) : null,
      });
    } catch (err) {
      select.value = previous ? previous.value : "";
      toast(err.message, "error");
      refresh({ force: "all" });
      return;
    }
    // Mirror what the server now renders, so the next comparison finds no difference.
    Array.from(select.options).forEach((o) => {
      o.defaultSelected = o === option;
    });
    select.value = value;
    select.closest(".cat-cell").className = "cat-cell" + (value ? " cat-" + option.dataset.color : "");
    select.closest("tr").dataset.category = value || "none";
    const leaves = state.category !== "" && state.category !== (value || "none");
    toast("カテゴリを「" + name + "」にしました。" + (leaves ? "今の絞り込みには含まれないため、一覧から外れます。" : ""));
    // Redraw the list only when the row has to disappear or move.
    refresh({ force: leaves || state.sort === "category" ? "all" : true });
  });

  /* ---------------------------------------------------------------- category editor */
  async function changeCategories(method, url, body, message) {
    try {
      await write(method, url, body);
    } catch (err) {
      toast(err.message, "error");
      await refresh({ force: "all" });
      return false;
    }
    if (message) toast(message);
    await refresh({ force: "all" });
    return true;
  }

  addForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = addForm.elements.name.value.trim();
    if (!name) return;
    const body = { name };
    if (addForm.elements.color.value !== "") body.color = Number(addForm.elements.color.value);
    const button = addForm.querySelector("button");
    button.disabled = true;
    try {
      if (await changeCategories("POST", "/api/categories", body, "カテゴリ「" + name + "」を追加しました。")) {
        addForm.reset();
        addForm.elements.name.focus();
      }
    } finally {
      button.disabled = false;
    }
  });

  categoryList.addEventListener("submit", (e) => {
    e.preventDefault();
    const item = e.target.closest(".cat-edit");
    const name = e.target.elements.name.value.trim();
    if (!item || !name) return;
    changeCategories("PATCH", "/api/categories/" + item.dataset.catId, { name }, "カテゴリの名前を保存しました。");
  });

  categoryList.addEventListener("change", (e) => {
    const item = e.target.closest(".cat-edit");
    if (!item || e.target.dataset.role !== "color") return;
    const body = { color: Number(e.target.value) };
    changeCategories("PATCH", "/api/categories/" + item.dataset.catId, body, "カテゴリの色を変更しました。");
  });

  categoryList.addEventListener("click", (e) => {
    const button = e.target.closest("button[data-role]");
    const item = button && button.closest(".cat-edit");
    if (!item || writes > 0) return;
    const role = button.dataset.role;
    if (role === "up" || role === "down") {
      const ids = Array.from(categoryList.querySelectorAll(".cat-edit"), (li) => Number(li.dataset.catId));
      const at = ids.indexOf(Number(item.dataset.catId));
      const to = role === "up" ? at - 1 : at + 1;
      if (to < 0 || to >= ids.length) return;
      [ids[at], ids[to]] = [ids[to], ids[at]];
      changeCategories("PUT", "/api/categories/order", { ids });
    } else if (role === "delete") {
      const { name, count, catId } = item.dataset;
      const note = Number(count) > 0 ? "（" + count + " 件が未分類になります）" : "";
      if (!window.confirm("カテゴリ「" + name + "」を削除しますか？\n録音は削除されません" + note + "。")) return;
      changeCategories("DELETE", "/api/categories/" + catId, undefined, "カテゴリ「" + name + "」を削除しました。");
    }
  });

  card.addEventListener("click", (e) => {
    if (!e.target.closest('[data-role="open-manager"]')) return;
    manager.open = true;
    addForm.elements.name.focus();
  });

  /* ---------------------------------------------------------------- keeping the list current */
  setInterval(() => {
    if (!document.hidden && !uploading) refresh();
  }, 5000);

  /* The header polls the queue (design §20): refresh at once when what runs or waits has changed. */
  let queueSignature = null;
  document.addEventListener("vv:queue", (e) => {
    const data = e.detail || {};
    const signature = [data.running, ...(data.waiting || [])]
      .filter(Boolean)
      .map((i) => [i.session_id, i.state, i.step, i.reason].join(":"))
      .sort()
      .join("|");
    const changed = queueSignature !== null && signature !== queueSignature;
    queueSignature = signature;
    if (changed && !uploading) refresh();
  });

  // Opened without a query: use the filters and order chosen last time.
  if (!window.location.search) {
    const stored = loadStored();
    if (stored && urlFor(Object.assign({ q: "" }, stored)) !== "/") {
      Object.assign(state, stored);
      showUrl();
      syncControls();
      refresh({ force: "all" });
    }
  }
})();
