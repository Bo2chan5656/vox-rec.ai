"use strict";
/* Choosing the part of an audio file to import (design §23). index.js attaches one editor to every chosen file.
   The waveform comes from the server (decoding a long recording here would run out of memory); playback uses
   the file itself through a blob: URL. All times are milliseconds from the start of the file. */
(function () {
  const MIN_MS = 1000; // like MIN_TRIM_MS on the server
  const NO_END_MS = 360000000; // "to the end" when the length is unknown; the server cuts it to the file's length
  const LABELS = 16; // px below the waveform for the time labels
  const TICKS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400]; // s
  const ERROR_ORDER = "開始は終了より 1 秒以上前にしてください。";
  const ERROR_FORMAT = "時刻は 90、1:30、1:02:03 のように入力してください。";
  let count = 0;
  let opened = null; // one editor is open at a time

  /* ---------------------------------------------------------------- time text */
  /* 0:12 / 0:12.5 / 1:02:03 */
  function format(ms) {
    const total = Math.floor(ms / 1000);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = String(total % 60).padStart(2, "0");
    const fraction = String(Math.floor(ms % 1000)).padStart(3, "0").replace(/0+$/, "");
    return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + s + (fraction ? "." + fraction : "");
  }

  const tenth = (ms) => Math.floor(ms / 100) * 100;

  /* ``SS``, ``M:SS`` or ``H:MM:SS``, each with optional decimals, also in full-width characters; null if invalid. */
  function parse(text) {
    const m = /^(?:(?:(\d{1,3}):)?(\d{1,4}):)?(\d{1,6})(?:\.(\d{1,3})\d*)?$/.exec(text.normalize("NFKC").trim());
    if (!m) return null;
    const [h, min, s] = [m[1], m[2], m[3]].map((v) => (v === undefined ? null : parseInt(v, 10)));
    if ((min !== null && (s > 59 || m[3].length > 2)) || (h !== null && min > 59)) return null;
    return ((h || 0) * 3600 + (min || 0) * 60 + s) * 1000 + parseInt((m[4] || "0").padEnd(3, "0"), 10);
  }

  /* ---------------------------------------------------------------- elements */
  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function button(text, className) {
    const b = make("button", "btn small-btn" + (className ? " " + className : ""), text);
    b.type = "button";
    return b;
  }

  function handle(side, label) {
    const h = make("div", "trim-handle trim-handle-" + side);
    h.tabIndex = 0;
    h.setAttribute("role", "slider");
    h.setAttribute("aria-label", label);
    h.setAttribute("aria-orientation", "horizontal");
    return h;
  }

  function timeInput(label, side) {
    const input = make("input", "trim-time trim-time-" + side);
    input.type = "text";
    input.size = 9;
    input.autocomplete = "off";
    const box = make("label", "", label);
    box.append(input);
    return { box, input };
  }

  async function requestPreview(file, signal) {
    const form = new FormData();
    form.append("file", file, file.name);
    let res;
    try {
      res = await fetch("/api/upload/preview", {
        method: "POST",
        headers: { "X-VoiceVault": "1" },
        body: form,
        signal,
      });
    } catch (e) {
      if (signal.aborted) throw e;
      throw new Error("サーバーに接続できません。");
    }
    const data = await res.json().catch(() => null);
    if (signal.aborted) throw new Error("aborted");
    if (!res.ok || !data || !Array.isArray(data.peaks) || !(data.duration_ms > 0)) {
      const err = new Error((data && typeof data.detail === "string" && data.detail) || "");
      err.final = res.status === 400; // not readable as audio: asking again would not help
      throw err;
    }
    return data;
  }

  /* ---------------------------------------------------------------- one editor */
  /* ``row``: the list item of the file. The toggle button, the chosen range and the editor are added to it. */
  function attach(file, row) {
    const id = "trim-" + ++count;
    const head = make("div", "pending-row");
    const range = make("span", "trim-range");
    const toggle = button("トリミング", "trim-toggle");
    toggle.setAttribute("aria-expanded", "false");
    toggle.setAttribute("aria-controls", id);
    toggle.setAttribute("aria-label", "トリミング（" + file.name + "）");
    range.hidden = true;
    head.append(make("span", "pending-name", file.name), range, toggle);
    row.append(head);

    let ui = null; // elements, made when the editor is first opened
    let audio = null;
    let url = null;
    let playable = true;
    let peaks = null;
    let loudest = 0;
    let previewLength = null; // the server's length wins over the browser's
    let audioLength = null;
    let request = null; // AbortController of the running preview
    let failure = null;
    let start = 0;
    let end = null; // null = the end of the file
    let position = 0; // playback position
    let stopAtEnd = true; // false while listening behind the selection
    let frame = 0;
    let disabled = false;

    const length = () => (previewLength !== null ? previewLength : audioLength);
    const endMs = () => (end !== null ? end : length());
    const whole = () => start === 0 && end === null;

    /* ---------------------------------------------------------------- the selection */
    /* Set the range as given; the caller has checked it. An end at (or behind) the end of the file is "no end". */
    function select(from, to) {
      const total = length();
      start = from;
      end = to === null || (total !== null && to >= total) ? null : to;
      showError("");
      showSelection();
    }

    /* The length became known (or changed a little): keep the range inside the file. */
    function fit() {
      const total = length();
      if (total === null) return;
      if (end !== null && end >= total) end = null;
      if (start > 0 && start > endMs() - MIN_MS) start = Math.max(0, tenth(endMs() - MIN_MS));
      showSelection(true);
    }

    function moveHandle(side, ms) {
      const total = length();
      if (side === "start") select(Math.max(0, Math.min(ms, endMs() - MIN_MS)), end);
      else select(start, Math.min(total, Math.max(ms, start + MIN_MS)));
    }

    /* For typed times and the playback position: refuse instead of moving to the nearest valid time. */
    function trySelect(from, to) {
      const total = length();
      if (total !== null && (from > total || (to !== null && Math.floor(to / 1000) > Math.floor(total / 1000)))) {
        return "ファイルの長さ（" + format(tenth(total)) + "）を超えています。";
      }
      const last = to === null || (total !== null && to > total) ? total : to;
      if (last !== null && last - from < MIN_MS && !(from === 0 && last === total)) return ERROR_ORDER;
      select(from, to);
      return "";
    }

    function rangeText() {
      const last = endMs();
      if (last === null) return format(start) + "〜最後まで";
      return format(start) + "〜" + format(tenth(last)) + "（" + format(tenth(last - start)) + "）";
    }

    /* ``keepTyped``: the user did not ask for this change, so a time being typed stays. */
    function showSelection(keepTyped) {
      range.hidden = whole();
      range.textContent = whole() ? "" : rangeText();
      if (!ui) return;
      const last = endMs();
      const texts = { start: format(start), end: last === null ? "" : format(end === null ? tenth(last) : end) };
      for (const side of ["start", "end"]) {
        const input = ui[side].input;
        if (keepTyped && isTyped(input)) continue;
        input.defaultValue = input.value = texts[side];
      }
      ui.end.input.placeholder = last === null ? "最後まで" : "";
      ui.length.textContent = last === null ? "" : "選んだ長さ " + format(tenth(last - start));
      ui.reset.disabled = disabled || whole();
      const total = length();
      if (total === null) return;
      place(ui.from, start);
      place(ui.to, last);
      slider(ui.from, 0, Math.max(0, last - MIN_MS), start);
      slider(ui.to, Math.min(total, start + MIN_MS), total, last);
      drawWave();
    }

    function slider(el, min, max, now) {
      el.setAttribute("aria-valuemin", String(min / 1000));
      el.setAttribute("aria-valuemax", String(max / 1000));
      el.setAttribute("aria-valuenow", String(now / 1000));
      el.setAttribute("aria-valuetext", format(tenth(now)));
    }

    /* ---------------------------------------------------------------- typed times */
    function showError(message, input) {
      if (!ui) return;
      ui.error.textContent = message;
      [ui.start.input, ui.end.input].forEach((i) => i.setAttribute("aria-invalid", String(i === input)));
    }

    const isTyped = (input) => input.value !== input.defaultValue;

    /* Take over what was typed. An invalid time shows a message and leaves the selection as it was. Both fields
       are read: a start behind the old end is accepted together with the new end. */
    function commit(input) {
      const times = { start, end };
      for (const side of ["start", "end"]) {
        const field = ui[side].input;
        if (!isTyped(field)) continue;
        const text = field.value.trim();
        times[side] = text === "" ? (side === "start" ? 0 : null) : parse(text);
        if (text !== "" && times[side] === null) {
          showError(ERROR_FORMAT, field);
          return;
        }
      }
      const error = trySelect(times.start, times.end);
      if (error) showError(error, input);
    }

    /* ---------------------------------------------------------------- the waveform */
    const place = (el, ms) => {
      el.style.left = (ms / length()) * 100 + "%";
    };

    function drawWave() {
      if (!ui || !row.isConnected || ui.box.hidden || ui.wave.hidden) return;
      const total = length();
      const { width, height } = ui.track.getBoundingClientRect();
      if (!width || !total) return;
      const scale = window.devicePixelRatio || 1;
      ui.canvas.width = Math.round(width * scale);
      ui.canvas.height = Math.round(height * scale);
      const g = ui.canvas.getContext("2d");
      g.scale(scale, scale);
      const css = getComputedStyle(document.documentElement);
      const color = (name) => css.getPropertyValue(name).trim();
      const waveHeight = height - LABELS;
      const left = (start / total) * width;
      const right = (endMs() / total) * width;

      g.fillStyle = color("--accent");
      g.globalAlpha = 0.1;
      g.fillRect(left, 0, right - left, waveHeight);
      const STEP = 3; // a 2 px bar and a gap
      for (let x = 0; x + 2 <= width; x += STEP) {
        const inside = x + 1 >= left && x + 1 <= right;
        let peak = 0;
        if (peaks && loudest > 0) {
          const first = Math.floor((x / width) * peaks.length);
          const last = Math.max(first + 1, Math.ceil(((x + STEP) / width) * peaks.length));
          for (let i = first; i < last && i < peaks.length; i++) peak = Math.max(peak, peaks[i]);
          peak /= loudest;
        }
        const h = Math.max(1, peak * (waveHeight - 4));
        g.fillStyle = color(inside ? "--accent" : "--muted");
        g.globalAlpha = inside ? 1 : 0.4;
        g.fillRect(x, (waveHeight - h) / 2, 2, h);
      }

      g.globalAlpha = 1;
      g.fillStyle = color("--muted");
      g.font = "11px " + getComputedStyle(document.body).fontFamily;
      g.textBaseline = "bottom";
      const endLabel = format(Math.floor(total / 1000) * 1000);
      const room = g.measureText(endLabel).width;
      const every = TICKS.find((t) => ((t * 1000) / total) * width >= room + 24) || total / 1000;
      for (let t = 0; t * 1000 < total; t += every) {
        const x = ((t * 1000) / total) * width;
        const text = format(t * 1000);
        const w = g.measureText(text).width;
        if (t > 0 && x + w / 2 > width - room - 12) break;
        g.fillText(text, t === 0 ? 0 : x - w / 2, height);
      }
      g.fillText(endLabel, width - room, height);
    }

    async function loadPreview() {
      if (peaks || request || disabled || (failure && failure.final)) return;
      failure = null;
      const mine = new AbortController();
      request = mine;
      showStatus();
      try {
        const data = await requestPreview(file, mine.signal);
        if (request !== mine) return;
        peaks = data.peaks;
        loudest = peaks.reduce((a, b) => Math.max(a, b), 0);
        previewLength = data.duration_ms;
        fit();
      } catch (e) {
        if (request !== mine) return; // closed meanwhile
        failure = { message: e.message, final: Boolean(e.final) };
      }
      request = null;
      showStatus();
    }

    function abortPreview() {
      if (!request) return;
      const running = request;
      request = null;
      running.abort();
    }

    function showStatus() {
      ui.wave.hidden = length() === null && !request;
      [ui.from, ui.to].forEach((el) => (el.hidden = length() === null));
      ui.wave.classList.toggle("is-loading", Boolean(request));
      ui.wave.setAttribute("aria-busy", String(Boolean(request)));
      const parts = [];
      if (request) {
        parts.push("波形を作っています…");
      } else if (failure) {
        parts.push("波形を作れませんでした" + (failure.message ? "（" + failure.message.replace(/。$/, "") + "）" : "") + "。");
        parts.push(length() === null ? "開始と終了の時刻を入力して範囲を決められます。" : "つまみか時刻の入力で範囲を決められます。");
      }
      if (!playable) parts.push("このファイルはブラウザで再生できないため、試聴はできません。");
      else if (peaks) parts.push("波形を押すと、その位置から再生します。");
      ui.status.textContent = parts.join("");
    }

    /* ---------------------------------------------------------------- playback */
    const isPlaying = () => Boolean(audio) && !audio.paused;

    function unplayable() {
      playable = false;
      pause();
      [ui.playback, ui.playhead].forEach((el) => (el.hidden = true));
      ui.track.classList.remove("is-playable");
      showStatus();
    }

    function openAudio() {
      if (audio || !playable) return;
      url = URL.createObjectURL(file);
      audio = new Audio();
      audio.preload = "metadata";
      audio.addEventListener("loadedmetadata", () => {
        if (!Number.isFinite(audio.duration) || audio.duration <= 0) return;
        audioLength = Math.round(audio.duration * 1000);
        fit();
        showPosition();
        showStatus();
      });
      audio.addEventListener("error", unplayable);
      ["play", "pause", "ended"].forEach((t) => audio.addEventListener(t, showPlaying));
      ["timeupdate", "seeked"].forEach((t) => audio.addEventListener(t, follow));
      audio.src = url;
    }

    function closeAudio() {
      cancelAnimationFrame(frame);
      if (audio) {
        audio.removeEventListener("error", unplayable); // removing the source reports an error
        audio.pause();
        audio.removeAttribute("src");
        audio.load();
        audio = null;
      }
      if (url) URL.revokeObjectURL(url);
      url = null;
    }

    function showPosition() {
      const total = length();
      ui.position.textContent = "再生位置 " + format(tenth(position));
      ui.playhead.hidden = !playable || total === null;
      if (total !== null) place(ui.playhead, Math.min(position, total));
    }

    function seek(ms) {
      position = ms;
      audio.currentTime = ms / 1000;
      showPosition();
    }

    /* Move the playhead and stop at the end of the selection. */
    function follow() {
      if (!audio) return;
      if (isPlaying() || audio.ended) {
        position = audio.currentTime * 1000;
        if (stopAtEnd && end !== null && position >= end) {
          audio.pause();
          seek(end);
        }
      }
      showPosition();
    }

    function animate() {
      cancelAnimationFrame(frame);
      if (!isPlaying()) return;
      follow();
      frame = requestAnimationFrame(animate);
    }

    function showPlaying() {
      ui.play.textContent = isPlaying() ? "一時停止" : "選んだ範囲を再生";
      if (isPlaying()) animate();
      else follow();
    }

    function playFrom(ms) {
      const last = endMs();
      stopAtEnd = last === null || ms < last;
      seek(ms);
      audio.play().catch((e) => {
        if (e.name === "NotSupportedError") unplayable();
      });
    }

    function pause() {
      if (audio) audio.pause();
    }

    function togglePlay() {
      if (isPlaying()) {
        pause();
        return;
      }
      const last = endMs();
      const inside = position >= start && (last === null || position < last - 50);
      playFrom(inside ? position : start);
    }

    /* ---------------------------------------------------------------- building and events */
    function startDrag(el, side, e) {
      if (disabled || e.button !== 0) return;
      e.preventDefault();
      el.focus({ preventScroll: true });
      el.setPointerCapture(e.pointerId);
      const box = ui.track.getBoundingClientRect();
      const total = length();
      const perPixel = total / box.width;
      const from = side === "start" ? start : endMs();
      const step = perPixel >= 500 ? 1000 : 100; // whole seconds are exact enough for a long file
      let moved = false;
      const move = (ev) => {
        if (ev.pointerId !== e.pointerId) return;
        const delta = (ev.clientX - e.clientX) * perPixel;
        if (!moved && Math.abs(ev.clientX - e.clientX) < 2) return; // a tap changes nothing
        moved = true;
        const ms = from + delta;
        moveHandle(side, ms >= total ? total : Math.round(ms / step) * step);
      };
      const done = (ev) => {
        if (ev.pointerId !== e.pointerId) return;
        el.removeEventListener("pointermove", move);
        ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => el.removeEventListener(t, done));
      };
      el.addEventListener("pointermove", move);
      ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => el.addEventListener(t, done));
    }

    function handleKey(side, e) {
      if (disabled || e.altKey || e.ctrlKey || e.metaKey) return;
      const now = side === "start" ? start : tenth(endMs());
      const step = e.shiftKey ? 10000 : 1000;
      const to = {
        ArrowLeft: now - step,
        ArrowDown: now - step,
        ArrowRight: now + step,
        ArrowUp: now + step,
        Home: 0,
        End: length(),
      }[e.key];
      if (to === undefined) return;
      e.preventDefault();
      moveHandle(side, to);
    }

    function build() {
      const box = make("div", "trim-editor");
      box.id = id;
      box.setAttribute("role", "group");
      box.setAttribute("aria-label", file.name + " のトリミング");
      ui = {
        box,
        wave: make("div", "trim-wave"),
        track: make("div", "trim-track is-playable"),
        canvas: make("canvas"),
        playhead: make("div", "trim-playhead"),
        from: handle("start", "開始"),
        to: handle("end", "終了"),
        status: make("p", "trim-status small muted"),
        playback: make("div", "trim-controls"),
        play: button("選んだ範囲を再生", "trim-play"),
        position: make("span", "trim-position small muted"),
        setStart: button("再生位置を開始にする", "trim-set-start"),
        setEnd: button("再生位置を終了にする", "trim-set-end"),
        start: timeInput("開始", "start"),
        end: timeInput("終了", "end"),
        length: make("span", "trim-length small"),
        reset: button("全体に戻す", "trim-reset"),
        error: make("p", "trim-error small"),
      };
      ui.canvas.setAttribute("aria-hidden", "true");
      ui.status.setAttribute("role", "status");
      ui.error.setAttribute("role", "alert");
      ui.error.id = id + "-error";
      ui.track.append(ui.canvas, ui.playhead, ui.from, ui.to);
      ui.wave.append(ui.track);
      ui.playback.append(ui.play, ui.position, ui.setStart, ui.setEnd);
      const times = make("div", "trim-controls trim-times");
      times.append(ui.start.box, ui.end.box, ui.length, ui.reset);
      box.append(ui.status, ui.wave, ui.playback, times, ui.error);
      row.append(box);

      ui.canvas.addEventListener("click", (e) => {
        if (disabled || !playable || length() === null) return;
        const rect = ui.track.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        playFrom(Math.min(ratio * length(), Math.max(0, length() - 100)));
      });
      [[ui.from, "start"], [ui.to, "end"]].forEach(([el, side]) => {
        el.addEventListener("pointerdown", (e) => startDrag(el, side, e));
        el.addEventListener("keydown", (e) => handleKey(side, e));
      });
      ui.play.addEventListener("click", togglePlay);
      ui.setStart.addEventListener("click", () => {
        const error = trySelect(Math.round(position / 100) * 100, end);
        if (error) showError(error);
      });
      ui.setEnd.addEventListener("click", () => {
        const error = trySelect(start, Math.round(position / 100) * 100);
        if (error) showError(error);
        else pause();
      });
      ui.reset.addEventListener("click", () => {
        select(0, null);
        ui.start.input.focus(); // the button is disabled now
      });
      [ui.start.input, ui.end.input].forEach((input) => {
        input.setAttribute("aria-describedby", ui.error.id);
        input.addEventListener("change", () => commit(input));
        input.addEventListener("keydown", (e) => {
          if (e.key !== "Enter" || e.isComposing) return;
          e.preventDefault(); // never start the import from here
          commit(input);
        });
      });
      new ResizeObserver(drawWave).observe(ui.track);
    }

    function open() {
      if (opened && opened !== close) opened();
      opened = close;
      if (!ui) build();
      ui.box.hidden = false;
      row.classList.add("is-trimming");
      toggle.textContent = "閉じる";
      toggle.setAttribute("aria-label", "トリミングを閉じる（" + file.name + "）");
      toggle.setAttribute("aria-expanded", "true");
      openAudio();
      loadPreview();
      showStatus();
      showSelection();
      showPosition();
    }

    function close() {
      if (opened === close) opened = null;
      if (!ui || ui.box.hidden) return;
      abortPreview();
      pause();
      showError(""); // a time that was not accepted is dropped
      showSelection();
      ui.box.hidden = true;
      row.classList.remove("is-trimming");
      toggle.textContent = "トリミング";
      toggle.setAttribute("aria-label", "トリミング（" + file.name + "）");
      toggle.setAttribute("aria-expanded", "false");
    }

    toggle.addEventListener("click", () => (ui && !ui.box.hidden ? close() : open()));
    const scheme = window.matchMedia("(prefers-color-scheme: dark)");
    scheme.addEventListener("change", drawWave);

    return {
      /* {start_ms, end_ms}, or null for the whole file */
      trim() {
        if (whole()) return null;
        const last = endMs();
        return { start_ms: Math.round(start), end_ms: Math.round(last === null ? NO_END_MS : last) };
      },
      /* false (with the field focused) while a typed time is not valid */
      check() {
        if (!ui || ui.box.hidden) return true;
        const input = [ui.start.input, ui.end.input].find((i) => i.getAttribute("aria-invalid") === "true");
        if (input) input.focus();
        return !input;
      },
      setDisabled(on) {
        if (disabled === on) return;
        disabled = on;
        toggle.disabled = on;
        if (!ui) return;
        [ui.play, ui.setStart, ui.setEnd, ui.start.input, ui.end.input].forEach((el) => (el.disabled = on));
        ui.reset.disabled = on || whole();
        [ui.from, ui.to].forEach((el) => {
          el.tabIndex = on ? -1 : 0;
          el.setAttribute("aria-disabled", String(on));
        });
        ui.box.classList.toggle("is-disabled", on);
        if (on) {
          abortPreview();
          pause();
          showStatus();
        } else if (!ui.box.hidden) {
          loadPreview();
        }
      },
      destroy() {
        abortPreview();
        closeAudio();
        scheme.removeEventListener("change", drawWave);
        if (opened === close) opened = null;
      },
    };
  }

  window.VV.trim = { attach, format, parse };
})();
