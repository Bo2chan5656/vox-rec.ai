"use strict";
/* Processing status card on the home page (design §20). Drawn from the "vv:queue" events of activity.js; elements
   are updated in place, so focus and layout survive the polling. */
(function () {
  const { $, api, toast, queue } = window.VV;
  const { clock, setText } = queue;
  const card = $("#queue-card");
  if (!card) return;
  const COLLAPSED = 5;
  const STARTING_MS = 10000; // a started runner shows up within this time, or the buttons come back
  const el = {
    line: $("#queue-line"),
    problems: $("#queue-problems"),
    now: $("#queue-now"),
    nowItem: $("#queue-now-item"),
    nowMeta: $("#queue-now-meta"),
    nowTitle: $("#queue-now-title"),
    nowDate: $("#queue-now-date"),
    nowKind: $("#queue-now-kind"),
    nowStep: $("#queue-now-step"),
    nowTime: $("#queue-now-time"),
    nowLocation: $("#queue-now-location"),
    nowProgress: $("#queue-now-progress"),
    question: $("#queue-question"),
    questionTitle: $("#queue-question-title"),
    waiting: $("#queue-waiting"),
    count: $("#queue-count"),
    list: $("#queue-list"),
    more: $("#queue-more"),
    questions: $("#queue-questions"),
    hint: $("#queue-hint"),
    actions: $("#queue-actions"),
    start: $("#queue-start"),
    force: $("#queue-force"),
    starting: $("#queue-starting"),
  };
  const rows = new Map(); // session id -> {li, parts}
  let last = null;
  let expanded = false;
  let startingUntil = 0;

  function setHidden(node, hidden) {
    if (node.hidden !== hidden) node.hidden = hidden;
  }

  function setLink(a, title, url) {
    setText(a, title);
    if (a.getAttribute("href") !== url) a.setAttribute("href", url);
  }

  function span(className) {
    const s = document.createElement("span");
    s.className = className;
    return s;
  }

  /* ---------------------------------------------------------------- 今の処理 */
  function renderNow(data) {
    const r = data.running;
    setHidden(el.now, !r && !data.question);
    [el.nowItem, el.nowMeta, el.nowProgress].forEach((n) => setHidden(n, !r));
    if (r) {
      setLink(el.nowTitle, r.title, r.url);
      setText(el.nowDate, r.recorded_at_label);
      setText(el.nowKind, r.kind_label);
      const percent = Math.round((r.progress || 0) * 100);
      setText(
        el.nowStep,
        r.step_label + "（" + r.step_index + "/" + r.step_total + "）" + (percent > 0 ? " " + percent + "%" : "")
      );
      setText(el.nowLocation, r.location_label);
      if (el.nowProgress.value !== percent) el.nowProgress.value = percent;
    }
    clock(el.nowTime, r ? r.elapsed_s : null, "経過 ");
    setHidden(el.question, !data.question);
    if (data.question) setLink(el.questionTitle, data.question.title, data.question.url);
  }

  /* ---------------------------------------------------------------- 待ち */
  function makeRow() {
    const li = document.createElement("li");
    const parts = {
      position: span("queue-pos"),
      title: document.createElement("a"),
      date: span("muted small"),
      kind: span("badge queue-kind"),
      step: span("small"),
      reason: span("queue-reason small"),
      detail: span("queue-detail muted small"),
    };
    parts.title.className = "queue-name";
    const body = document.createElement("div");
    body.className = "queue-body";
    const head = document.createElement("div");
    head.className = "queue-row";
    head.append(parts.title, parts.date, parts.kind);
    const meta = document.createElement("div");
    meta.className = "queue-meta";
    meta.append(parts.step, parts.reason, parts.detail);
    body.append(head, meta);
    li.append(parts.position, body);
    return { li, parts };
  }

  function updateRow(row, item) {
    const p = row.parts;
    setText(p.position, String(item.position));
    setLink(p.title, item.title, item.url);
    setText(p.date, item.recorded_at_label);
    setText(p.kind, item.kind_label);
    setText(p.step, "次：" + item.step_label + "（" + item.location_label + "）");
    setText(p.reason, item.reason_label || "");
    if (row.li.dataset.reason !== item.reason) row.li.dataset.reason = item.reason || "";
    setText(p.detail, item.detail || "");
    setHidden(p.detail, !item.detail);
  }

  function renderWaiting(data) {
    const items = data.waiting;
    const shown = expanded ? items : items.slice(0, COLLAPSED);
    setHidden(el.waiting, items.length === 0 && !data.questions_waiting);
    setText(el.count, items.length ? items.length + " 件" : "");
    setHidden(el.list, items.length === 0);

    const keep = new Set(shown.map((i) => i.session_id));
    rows.forEach((row, sid) => {
      if (keep.has(sid)) return;
      row.li.remove();
      rows.delete(sid);
    });
    shown.forEach((item, index) => {
      let row = rows.get(item.session_id);
      if (!row) {
        row = makeRow();
        rows.set(item.session_id, row);
      }
      updateRow(row, item);
      const at = el.list.children[index] || null;
      if (at !== row.li) el.list.insertBefore(row.li, at); // only when the order really changed
    });

    const rest = items.length - COLLAPSED;
    setHidden(el.more, rest <= 0);
    if (rest > 0) setText(el.more, expanded ? "閉じる" : "ほか " + rest + " 件を表示");
    if (el.more.getAttribute("aria-expanded") !== String(expanded)) {
      el.more.setAttribute("aria-expanded", String(expanded));
    }

    setHidden(el.questions, !data.questions_waiting);
    setText(el.questions, data.questions_waiting ? "AI への質問 " + data.questions_waiting + " 件（録音の処理より先に答えます）" : "");
  }

  /* ---------------------------------------------------------------- hint and start buttons */
  function renderActions(data) {
    if (data.runner_active) startingUntil = 0;
    const starting = performance.now() < startingUntil;
    // Without force the runner skips what the run condition holds back: offer that button only if it does something.
    const normal = data.can_start && (data.questions_waiting > 0 || data.waiting.some((i) => !i.blocked));
    const force = data.can_start && data.blocked_by_condition;
    setHidden(el.actions, !normal && !force);
    setHidden(el.start, !normal);
    setHidden(el.force, !force);
    el.start.disabled = starting;
    el.force.disabled = starting;
    el.force.classList.toggle("btn-primary", !normal);
    setText(el.starting, starting ? "開始しています…" : "");
    const hint = starting ? null : data.hint;
    setHidden(el.hint, !hint);
    setText(el.hint, hint || "");
  }

  function renderHead(data) {
    const idle = !data.running && !data.question && !data.waiting.length && !data.questions_waiting;
    const state = data.running || data.question ? "running" : idle ? "idle" : "waiting";
    if (card.dataset.state !== state) card.dataset.state = state;
    setText(el.line, idle ? "処理中・待ちの録音はありません。" : ""); // the sections below say the rest
    const problems = [];
    if (data.failed) problems.push("失敗 " + data.failed + " 件");
    if (data.stopped) problems.push("停止 " + data.stopped + " 件");
    setHidden(el.problems, problems.length === 0);
    setText(el.problems, problems.join("・"));
  }

  function render(data) {
    last = data;
    renderHead(data);
    renderNow(data);
    renderWaiting(data);
    renderActions(data);
  }

  /* Nothing is known any more: do not leave an old state on the screen. */
  function renderError() {
    last = null;
    card.dataset.state = "error";
    setText(el.line, "状態を取得できません。");
    clock(el.nowTime, null);
    [el.problems, el.now, el.waiting, el.hint, el.actions].forEach((n) => setHidden(n, true));
  }

  async function start(force) {
    startingUntil = performance.now() + STARTING_MS;
    if (last) renderActions(last);
    try {
      const data = await api("POST", "/api/queue/run", { force });
      toast(data.message);
      if (!data.started) startingUntil = 0;
    } catch (e) {
      startingUntil = 0;
      toast(e.message, "error");
    }
    if (last) renderActions(last);
    document.dispatchEvent(new CustomEvent("vv:queue-refresh"));
  }

  el.start.addEventListener("click", () => start(false));
  el.force.addEventListener("click", () => start(true));
  el.more.addEventListener("click", () => {
    expanded = !expanded;
    if (last) renderWaiting(last);
  });
  document.addEventListener("vv:queue", (e) => render(e.detail));
  document.addEventListener("vv:queue-error", renderError);
  if (queue.last) render(queue.last);
})();
