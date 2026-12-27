"use strict";
/* The memo field (design §22), used by the import form (index.js) and the recording page (session.js):
   character count, limits, and reading text files into the field. Files are read here and never uploaded. */
(function () {
  const { $, toast } = window.VV;
  const MAX_FILE_BYTES = 1000000;
  // Control characters that do not occur in text files (tab, LF, VT, FF and CR do).
  const BINARY_RE = /[\u0000-\u0008\u000e-\u001a\u001c-\u001f]/;

  const normalize = (text) => text.replace(/\r\n?/g, "\n").trim();
  const count = (text) => Array.from(text).length; // characters like Python counts them, not UTF-16 units
  const num = (n) => n.toLocaleString("ja-JP");

  /* Text of a file's bytes, or null if it is not text: UTF-16 with a BOM, UTF-8, then Shift_JIS. */
  function decode(bytes) {
    let encodings = ["utf-8", "shift_jis"];
    if (bytes[0] === 0xff && bytes[1] === 0xfe) encodings = ["utf-16le"];
    else if (bytes[0] === 0xfe && bytes[1] === 0xff) encodings = ["utf-16be"];
    for (const encoding of encodings) {
      try {
        const text = new TextDecoder(encoding, { fatal: true }).decode(bytes);
        return BINARY_RE.test(text) || text.startsWith("%PDF-") ? null : text;
      } catch (e) {
        /* not this encoding */
      }
    }
    return null;
  }

  async function readFile(file) {
    const name = "「" + file.name + "」";
    if (file.size > MAX_FILE_BYTES) throw new Error(name + "は大きすぎます。テキストのファイルを選んでください。");
    let bytes;
    try {
      bytes = new Uint8Array(await file.arrayBuffer());
    } catch (e) {
      throw new Error(name + "を読み込めません。");
    }
    const text = decode(bytes);
    if (text === null) {
      throw new Error(name + "はテキストとして読み込めません。txt や md などのテキストのファイルを選んでください。");
    }
    return normalize(text);
  }

  /* Wire up one field. ``onChange`` runs after every change, typed or not. */
  function attach(box, onChange) {
    const area = $("textarea", box);
    const load = $(".memo-load", box);
    const input = $(".memo-file", box);
    const counter = $(".memo-count", box);
    const note = $(".memo-note", box);
    const maxStore = parseInt(box.dataset.maxStore, 10);
    const maxSummary = parseInt(box.dataset.maxSummary, 10);

    const value = () => normalize(area.value);
    const tooLong = () => count(value()) > maxStore;

    function noteFor(n) {
      if (n > maxStore) return "メモは " + num(maxStore) + " 文字までです。短くしてください。";
      if (n > 0 && maxSummary === 0) return "今の設定では、メモを要約に渡しません。";
      if (n > maxSummary) return "要約に渡すのは先頭の " + num(maxSummary) + " 文字までです。";
      return "";
    }

    function update() {
      const n = count(value());
      counter.textContent = num(n) + " 文字";
      const text = noteFor(n);
      if (note.textContent !== text) note.textContent = text; // a live region: only when it changes
      box.classList.toggle("over", n > maxStore);
      area.setAttribute("aria-invalid", String(n > maxStore));
      if (onChange) onChange();
    }

    async function addFiles(files) {
      const texts = [];
      const errors = [];
      load.disabled = true;
      for (const file of files) {
        try {
          const text = await readFile(file);
          if (text) texts.push(text);
          else errors.push("「" + file.name + "」は空です。");
        } catch (e) {
          errors.push(e.message);
        }
      }
      load.disabled = area.disabled;
      if (texts.length) {
        const before = area.value.trimEnd();
        area.value = (before ? [before] : []).concat(texts).join("\n\n");
        area.scrollTop = area.scrollHeight;
        update();
      }
      if (errors.length) toast(errors.join("\n"), "error");
      else toast("テキストをメモに追加しました。");
    }

    area.addEventListener("input", update);
    load.addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
      const files = Array.from(input.files);
      input.value = ""; // the same file can be chosen again
      if (files.length) addFiles(files);
    });
    update();

    return {
      value,
      tooLong,
      focus: () => area.focus(),
      clear() {
        area.value = "";
        update();
      },
      setDisabled(on) {
        area.disabled = on;
        load.disabled = on;
      },
    };
  }

  window.VV.memo = { attach, normalize };
})();
