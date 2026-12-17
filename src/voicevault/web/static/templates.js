"use strict";
/* Summary template list and editor (design §16). Vanilla JS; uses VV.api / VV.toast from common.js. */
(function () {
  const { api, toast } = window.VV;
  const FLASH_KEY = "vv-template-flash";
  const SECTIONS = ["system", "structure", "single", "map", "reduce"];
  const KNOWN = ["transcript", "notes", "date", "duration", "speakers", "part", "structure"];
  const MARKER_RE = /^===[ \t]*([A-Za-z_]+)[ \t]*===[ \t]*$/m;

  function flash(message) {
    try {
      sessionStorage.setItem(FLASH_KEY, message);
    } catch (e) {
      /* storage unavailable: the toast is simply skipped */
    }
  }

  function showFlash() {
    let message = null;
    try {
      message = sessionStorage.getItem(FLASH_KEY);
      sessionStorage.removeItem(FLASH_KEY);
    } catch (e) {
      /* ignore */
    }
    if (message) toast(message);
  }
  showFlash();

  /* ------------------------------------------------------------------ list page */
  const list = document.getElementById("tpl-list");
  if (list) {
    list.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-act]");
      if (!btn) return;
      const card = btn.closest(".tpl");
      const name = card.dataset.name;
      const title = card.dataset.title || name;
      const act = btn.dataset.act;
      let request;
      if (act === "default") {
        request = () => api("POST", "/api/templates/" + encodeURIComponent(name) + "/default");
        flash("「" + title + "」を既定のテンプレートにしました。");
      } else if (act === "restore") {
        if (!confirm("「" + title + "」への変更を捨てて、同梱の内容に戻します。よろしいですか？")) return;
        request = () => api("DELETE", "/api/templates/" + encodeURIComponent(name));
        flash("「" + title + "」を同梱の内容に戻しました。");
      } else if (act === "delete") {
        if (!confirm("テンプレート「" + title + "」を削除します。元に戻せません。よろしいですか？")) return;
        request = () => api("DELETE", "/api/templates/" + encodeURIComponent(name));
        flash("「" + title + "」を削除しました。");
      } else {
        return;
      }
      list.querySelectorAll("button").forEach((b) => (b.disabled = true));
      try {
        await request();
        location.reload();
      } catch (e) {
        try {
          sessionStorage.removeItem(FLASH_KEY);
        } catch (e2) {
          /* ignore */
        }
        toast(e.message, "error");
        list.querySelectorAll("button").forEach((b) => (b.disabled = false));
      }
    });
    return;
  }

  /* ------------------------------------------------------------------ editor page */
  const form = document.getElementById("tpl-form");
  if (!form) return;
  const isNew = form.dataset.mode === "new";
  const initialKind = form.dataset.kind;
  const maxSection = parseInt(form.dataset.maxSection, 10) || 20000;
  const fields = {
    name: document.getElementById("f-name"),
    title: document.getElementById("f-title"),
    description: document.getElementById("f-description"),
  };
  SECTIONS.forEach((s) => (fields[s] = document.getElementById("f-" + s)));
  const warningsEl = document.getElementById("tpl-warnings");
  const errorEl = document.getElementById("tpl-error");
  const dirtyEl = document.getElementById("tpl-dirty");
  const saveButtons = [document.getElementById("tpl-save"), document.getElementById("tpl-save-2")];
  let saving = false;

  function snapshot() {
    return JSON.stringify(Object.keys(fields).map((k) => fields[k].value));
  }
  let saved = snapshot();
  const isDirty = () => !saving && snapshot() !== saved;

  function placeholders(text) {
    const out = [];
    const re = /\{(\w+)\}/g;
    let m;
    while ((m = re.exec(text))) out.push(m[1]);
    return out;
  }

  // Same checks as summarize.templates.template_warnings (the server's list is shown after saving).
  function computeWarnings() {
    const v = (s) => fields[s].value;
    const uses = (s, key) => placeholders(v(s)).includes(key);
    const out = [];
    if (!uses("single", "transcript")) out.push("single に {transcript} がありません。文字起こしが要約に渡りません。");
    if (!uses("map", "transcript")) out.push("map に {transcript} がありません。長い録音のパートが要約に渡りません。");
    if (!uses("reduce", "notes")) out.push("reduce に {notes} がありません。各パートのメモがまとめに渡りません。");
    const used = SECTIONS.filter((s) => s !== "structure").some((s) => uses(s, "structure"));
    const structure = v("structure").trim();
    if (used && !structure) out.push("{structure} を使っていますが、structure が空です。");
    if (structure && !used) out.push("structure に書いた内容は、{structure} がないとどこにも入りません。");
    const unknown = [];
    SECTIONS.forEach((s) =>
      placeholders(v(s)).forEach((k) => {
        if (!KNOWN.includes(k) && !unknown.includes(k)) unknown.push(k);
      })
    );
    unknown.forEach((k) => out.push("{" + k + "} は使えないプレースホルダーです。そのまま文字として送られます。"));
    SECTIONS.forEach((s) => {
      const m = MARKER_RE.exec(v(s));
      if (m) out.push(s + " に、セクションの区切りと同じ形の行（" + m[0].trim() + "）があります。この行があると保存できません。");
    });
    return out;
  }

  function renderWarnings(items) {
    warningsEl.textContent = "";
    items.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      warningsEl.appendChild(li);
    });
    warningsEl.hidden = items.length === 0;
  }

  function showError(message) {
    errorEl.textContent = message || "";
    errorEl.hidden = !message;
  }

  function grow(ta) {
    ta.style.height = "auto";
    ta.style.height = ta.scrollHeight + 2 + "px";
  }

  function updateCounts() {
    SECTIONS.forEach((s) => {
      const el = form.querySelector('[data-count-for="' + s + '"]');
      if (!el) return;
      const n = fields[s].value.length;
      el.textContent = String(n);
      el.parentElement.classList.toggle("over", n > maxSection);
    });
  }

  function refresh() {
    renderWarnings(computeWarnings());
    updateCounts();
    dirtyEl.hidden = !isDirty();
  }

  SECTIONS.forEach((s) => {
    fields[s].addEventListener("input", () => {
      grow(fields[s]);
      refresh();
    });
  });
  ["title", "description", "name"].forEach((k) => fields[k].addEventListener("input", refresh));
  SECTIONS.forEach((s) => grow(fields[s]));
  window.addEventListener("resize", () => SECTIONS.forEach((s) => grow(fields[s])));
  refresh();

  function body() {
    const b = {};
    Object.keys(fields).forEach((k) => (b[k] = fields[k].value));
    if (!isNew) delete b.name;
    return b;
  }

  async function save() {
    if (saving) return;
    saving = true;
    saveButtons.forEach((b) => (b.disabled = true));
    showError("");
    try {
      let data;
      if (isNew) {
        data = await api("POST", "/api/templates", body());
        flash("テンプレート「" + (data.template.title || data.template.name) + "」を作成しました。");
        saved = snapshot();
        location.href = "/templates/" + encodeURIComponent(data.template.name) + "/edit";
        return;
      }
      data = await api("PUT", "/api/templates/" + encodeURIComponent(form.dataset.name), body());
      saved = snapshot();
      if (data.template.kind !== initialKind) {
        flash("「" + (data.template.title || data.template.name) + "」を保存しました（同梱を上書きしました）。");
        location.reload();
        return;
      }
      // Show what the server stored (trimmed values) and its warnings.
      SECTIONS.forEach((s) => (fields[s].value = data.template[s]));
      fields.title.value = data.template.title;
      fields.description.value = data.template.description;
      SECTIONS.forEach((s) => grow(fields[s]));
      saved = snapshot();
      toast("保存しました。");
      saving = false;
      refresh();
      renderWarnings(data.warnings || []);
    } catch (e) {
      saving = false;
      showError(e.message);
      toast(e.message, "error");
    } finally {
      saveButtons.forEach((b) => (b.disabled = false));
      if (saving) saving = false;
    }
  }

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    save();
  });
  document.addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && !ev.altKey && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      save();
    }
  });
  window.addEventListener("beforeunload", (ev) => {
    if (isDirty()) {
      ev.preventDefault();
      ev.returnValue = "";
    }
  });

  /* ------------------------------------------------------------------ bundled content (overrides) */
  const details = document.getElementById("tpl-builtin");
  if (details) {
    const target = document.getElementById("tpl-builtin-body");
    let bundled = null;
    async function loadBundled() {
      if (bundled) return bundled;
      const data = await api("GET", "/api/templates/" + encodeURIComponent(form.dataset.name));
      bundled = data.builtin;
      return bundled;
    }
    details.addEventListener("toggle", async () => {
      if (!details.open || target.childElementCount) return;
      try {
        const b = await loadBundled();
        if (!b) {
          target.textContent = "同梱の内容を取得できませんでした。";
          return;
        }
        SECTIONS.forEach((s) => {
          const h = document.createElement("h3");
          h.textContent = s;
          const pre = document.createElement("pre");
          pre.textContent = b[s] || "（空）";
          target.append(h, pre);
        });
      } catch (e) {
        toast(e.message, "error");
      }
    });
    document.getElementById("tpl-load-builtin").addEventListener("click", async () => {
      try {
        const b = await loadBundled();
        if (!b) return;
        if (isDirty() && !confirm("入力中の内容を同梱の内容に置き換えます。よろしいですか？")) return;
        fields.title.value = b.title;
        fields.description.value = b.description;
        SECTIONS.forEach((s) => {
          fields[s].value = b[s];
          grow(fields[s]);
        });
        refresh();
        toast("同梱の内容を読み込みました。保存するまで反映されません。");
      } catch (e) {
        toast(e.message, "error");
      }
    });
  }
})();
