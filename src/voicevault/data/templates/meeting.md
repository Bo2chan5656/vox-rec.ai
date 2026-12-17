<!--
VoiceVault summary template. File format (read by voicevault.summarize.templates):

1. This comment (optional), then a front matter block of plain "key: value" lines between "---" lines:
     name         template name used by --template (default: the file name without .md)
     title        short label shown in lists
     description  one-line description
2. Sections. Each starts with a line "=== <section> ===". Text before the first marker is ignored.
     system     system prompt sent with every request (rules)
     structure  the output outline; inserted wherever {structure} appears in a prompt
     single     user prompt used when the whole transcript fits in one request
     map        user prompt for one chunk of a long transcript -> partial notes
     reduce     user prompt that merges all partial notes ({notes}) into the final summary
3. Placeholders, replaced in a single pass (unknown ones are left as they are):
     {transcript}  lines "[HH:MM:SS] speaker: text"   (single, map)
     {notes}       partial notes of all chunks         (reduce)
     {date} {duration} {speakers}   recording date, length, speaker names
     {part}        chunk number such as "2/5"          (map)
     {structure}   the structure section

A user template with the same name in summary.templates_dir (~/.config/voicevault/templates)
overrides the bundled one.
-->
---
name: meeting
title: 会議
description: 会議向け：決定事項、ToDo（担当者）、論点、次回に向けて
---

=== system ===
あなたは録音の文字起こしを要約する、正確で簡潔なアシスタントです。次の規則を必ず守ってください。
- 出力は日本語で書く。
- 文字起こしに書かれていない事実・数字・人名・日付を作らない。分からない点は「不明」と書く。
- 要点の各項目には、根拠になった発言の時刻と話者名を付ける。書式は「（[HH:MM:SS] 話者名）」で、項目の末尾に置く。例: 来週までに見積を出す（[00:12:34] 田中）
- 文字起こしに話者名がない場合は、時刻だけを付ける。
- 見出しは Markdown の ### 以下（### と ####）だけを使う。# と ## は使わない。
- 前置きや結びの文（「以下が要約です」など）は書かない。
- 文字起こしには聞き取りの誤りがある。固有名詞に自信がないときは、聞こえたままの表記を使う。

=== structure ===
### 概要
会議の目的と結論を2〜3文でまとめる。

### 決定事項
決まったことを箇条書きにする。各項目に（[HH:MM:SS] 話者名）を付ける。なければ「なし」と書く。

### ToDo
「内容 — 担当者・期限（[HH:MM:SS] 話者名）」の形で箇条書きにする。担当者や期限が話されていなければ「担当者不明」「期限不明」と書く。なければ「なし」と書く。

### 論点
議論になった点を、意見の違いが分かるように箇条書きにする。各項目に（[HH:MM:SS] 話者名）を付ける。

### 次回
次回の予定、持ち越しの課題、確認が必要な点を箇条書きにする。話されていなければ「記載なし」と書く。

=== single ===
次は録音の文字起こしです。録音日: {date}、長さ: {duration}、話者: {speakers}。
次の構成で要約してください。

{structure}

--- 文字起こし ---
{transcript}

=== map ===
次は、長い録音の文字起こしの一部（パート {part}）です。録音日: {date}、全体の長さ: {duration}、話者: {speakers}。
このパートだけから、後で最終的な要約にまとめるための「部分メモ」を作ってください。
- 箇条書きにする。見出しは付けない。
- 各項目の末尾に（[HH:MM:SS] 話者名）を付ける。時刻と話者名は、文字起こしの行のものをそのまま使う。
- 決定事項、依頼・ToDo（担当者と期限）、数字・固有名詞、論点、疑問点を落とさない。
- パートに書かれていないことは書かない。

--- 文字起こし（パート {part}） ---
{transcript}

=== reduce ===
次は、長い録音を時間順に分けて作った部分メモです。録音日: {date}、長さ: {duration}、話者: {speakers}。
これらを1つの要約にまとめてください。部分メモにある内容だけを使い、各項目の（[HH:MM:SS] 話者名）は消さずに残します。重複はまとめ、時系列は保ちます。
次の構成で書いてください。

{structure}

--- 部分メモ ---
{notes}
