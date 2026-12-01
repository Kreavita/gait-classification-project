"use strict";
const content = document.querySelector("#content");
const profiles = new Map(study.models.map((model) => [model.id, model]));
const pct = (value) => (value * 100).toFixed(1) + "%";
const esc = (text) =>
  String(text).replace(
    /[&<>"']/g,
    (c) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[c]),
  );
const metricNames = {
  macro_f1: "Macro-F1",
  balanced_accuracy: "Balanced accuracy",
  accuracy: "Accuracy",
};
const recipes = {
  retain_v3: "Frame threshold · v3",
  background_v4: "Temporal background · v4",
};
const pageTitles = {
  pilot: [
    "Mixed indoor/outdoor pilot",
    "Fifteen classifiers, one participant-disjoint split. Scores count 25 held-out walks from 11 people. Select a model to inspect its decisions.",
  ],
  indoor: [
    "Indoor cross-validation",
    "Four participant groups rotate through testing. Each walk contributes one held-out prediction per method. Compare models within the same task.",
  ],
  preparation: [
    "From thermal frames to model inputs",
    "The accepted recordings, accepted masks and independent participants answer different questions about data quality.",
  ],
  retrieval: [
    "Person retrieval",
    "Historical three-archive study. The gallery contains a normal walk for each of two test people. A bag or fast walk is the query.",
  ],
  protocols: [
    "Other protocols",
    "Configurations and measurement status in this study snapshot. A missing measurement has no numerical score.",
  ],
};
const state = {
  page: "",
  task: "condition_classification",
  recipe: "background_v4",
  metric: "macro_f1",
  query: "",
  selected: null,
};
function bar(value) {
  return '<div class="track" aria-hidden="true"><i style="width:' +
    (100 * value) + '%"></i></div>';
}
function options(entries, selected) {
  return Object.entries(entries).map(([key, label]) =>
    '<option value="' + esc(key) + '"' + (key === selected ? " selected" : "") +
    ">" + esc(label) + "</option>"
  ).join("");
}
function stat(label, value) {
  return "<div><b>" + esc(value) + "</b><small>" + esc(label) +
    "</small></div>";
}
function panel(title, paragraph) {
  return '<article class="panel"><h3>' + esc(title) + "</h3><p>" +
    esc(paragraph) + "</p></article>";
}
function matrix(row) {
  const labels = row.confusion_matrix.length === 3
    ? ["Normal", "Bag", "Fast"]
    : ["Normal", "Fast"];
  const head = labels.map((c) => '<th scope="col">' + c + "</th>").join("");
  const body = row.confusion_matrix.map((values, i) =>
    '<tr><th scope="row">' + labels[i] + "</th>" + values.map((v, j) =>
      '<td class="' + (i === j ? "diag" : "") + '">' + v + "</td>"
    ).join("") + "</tr>"
  ).join("");
  return '<h4>Test predictions</h4><table class="matrix"><caption class="sub">Walks by actual condition (rows) and prediction (columns)</caption><thead><tr><th scope="col">Actual</th>' +
    head + "</tr></thead><tbody>" + body + "</tbody></table>";
}
function modelDetail(row) {
  const p = profiles.get(row.id);
  const extra = row.folds
    ? "<h4>Outer-fold macro-F1</h4><p>" + row.folds.map((v, i) =>
      "Fold " + (i + 1) + " · " + pct(v)
    ).join("　") + "</p>"
    : '<p class="meta">Selected validation macro-F1 ' + pct(row.validation) +
      " · Full-run time " + Math.floor(row.seconds / 60) + "m " +
      Math.floor(row.seconds % 60) + "s</p>";
  return '<div class="code">' + esc(p.id) + " / " + esc(p.family) +
    "</div><h3>" + esc(p.name) + '</h3><p class="flow">' + esc(p.flow) +
    "</p><p>" + esc(p.architecture) + '</p><p class="sub">' + esc(p.fit) +
    '</p><div class="stats">' +
    Object.entries(metricNames).map(([k, label]) => stat(label, pct(row[k])))
      .join("") +
    "</div>" + matrix(row) + extra +
    '<h4>Study finding</h4><p class="readout">' + esc(p.finding) + "</p>";
}
function ranking() {
  const rows =
    (state.page === "pilot"
      ? study.pilot
      : study.indoor.filter((r) =>
        r.task === state.task && r.detector === state.recipe
      ))
      .filter((r) =>
        (r.id + " " + profiles.get(r.id).name).toLowerCase().includes(
          state.query.trim().toLowerCase(),
        )
      )
      .sort((a, b) => b[state.metric] - a[state.metric]);
  const selected = rows.find((r) => r.id === state.selected) || rows[0];
  state.selected = selected?.id;
  document.querySelector("#rank").innerHTML =
    rows.map((r) =>
      '<button class="model" data-id="' + esc(r.id) + '" aria-pressed="' +
      (r === selected) + '"><b>' + esc(profiles.get(r.id).name) +
      '</b><span class="measure">' + pct(r[state.metric]) + "</span>" +
      bar(r[state.metric]) + "</button>"
    ).join("") || "<p>No matching classifiers.</p>";
  document.querySelector("#detail").innerHTML = selected
    ? modelDetail(selected)
    : "Clear the search to see experiment results.";
}
function scoresPage() {
  const indoor = state.page === "indoor";
  let filters = '<label>Rank by<select id="metric">' +
    options(metricNames, state.metric) + "</select></label>";
  if (indoor) {
    filters += '<label>Task<select id="task">' +
      options({
        condition_classification: "Normal / bag / fast",
        pace_classification: "Normal / fast",
      }, state.task) +
      '</select></label><label>Preparation<select id="recipe">' +
      options(recipes, state.recipe) + "</select></label>";
  }
  content.insertAdjacentHTML(
    "beforeend",
    '<div class="layout"><section class="panel"><h3>Classifier comparison</h3><div class="filters">' +
      filters +
      '<label>Find a classifier<input id="query" type="search" placeholder="Name or experiment ID"></label></div><div class="list" id="rank"></div></section><article id="detail" class="panel detail" aria-label="Selected classifier"></article></div>',
  );
  for (const field of ["metric", "task", "recipe"]) {
    document.getElementById(field)?.addEventListener("change", (e) => {
      state[field] = e.target.value;
      ranking();
    });
  }
  document.querySelector("#query").addEventListener("input", (e) => {
    state.query = e.target.value;
    ranking();
  });
  document.querySelector("#rank").addEventListener("click", (e) => {
    const id = e.target.closest("button")?.dataset.id;
    if (id) {
      state.selected = id;
      ranking();
      document.querySelector("#rank [aria-pressed=true]").focus({
        preventScroll: true,
      });
      if (matchMedia("(max-width:760px)").matches) {
        document.querySelector("#detail").scrollIntoView({ block: "start" });
      }
    }
  });
  ranking();
}
function preparation() {
  const cards = [
    [
      "Audit and group",
      "The inventory links grayscale and colour exports of a walk by source recording. Approved spelling aliases unify folder labels. The split validator checks participant, source and duplicate-frame overlap before training.",
    ],
    [
      "v2 · Strict foreground",
      "Bright, upright components supplied cropped masks. In the early three-archive retrieval cohort, 40 of 64 walks had a contiguous 16-frame window. Requiring all three conditions left 36.",
    ],
    [
      "v3 · Frame threshold",
      "Bright and dark Otsu thresholds admit more candidates. Choosing the largest plausible component can select a wall or court marking. Thermal frames can remain usable when the mask fails.",
    ],
    [
      "v4 · Temporal background",
      "A recording-local median from up to 48 frames and a noise threshold reveal moving components. Position and size constrain tracking. Stationary occupancy, camera overlays and detached cold bags can still produce errors.",
    ],
  ];
  const rows = study.qc.map((q) =>
    '<tr><th scope="row">' + esc(recipes[q.recipe]) + "</th><td>" +
    pct(q.detected / q.frames) + "</td><td>" + pct(q.box) + "</td><td>" +
    pct(q.variation) + "</td></tr>"
  ).join("");
  content.insertAdjacentHTML(
    "beforeend",
    '<div class="grid">' + cards.map((c) => panel(...c)).join("") +
      '</div><section class="panel" style="margin-top:16px"><h3>Indoor mask quality</h3><p class="sub">64 recordings · 20,254 frames. Box area and relative mask-area variation are medians across recordings.</p><table><thead><tr><th>Detector</th><th>Mask coverage</th><th>Box / scene area</th><th>Relative area MAD</th></tr></thead><tbody>' +
      rows +
      "</tbody></table><h4>What to inspect</h4><p>All-frame coverage in v3 coincided with boxes covering roughly two thirds of the typical indoor scene. The smaller v4 boxes were more stable. Neither measure proves that a mask contains the complete walker. In the mixed pilot, v4 accepted 19,947 of 20,254 indoor frames (98.5%) and 27,899 of 43,796 outdoor frames (63.7%). In the dataset explorer, compare the overlay, the crop and the rejected frames at the same source index.</p></section>",
  );
}
function retrieval() {
  const grouped = Map.groupBy
    ? Map.groupBy(study.retrieval, (r) => r.id)
    : study.retrieval.reduce(
      (map, r) => map.set(r.id, [...(map.get(r.id) || []), r]),
      new Map(),
    );
  const rows = [...grouped.entries()].map(([id, records]) => {
    const avg = (k) =>
      pct(records.reduce((sum, r) => sum + r[k], 0) / records.length);
    const name = profiles.get(id.replace("E", "C")).name;
    return '<tr><th scope="row">' + esc(name) + " <small>" + esc(id) +
      "</small></th><td>" + avg("bag") + "</td><td>" + avg("fast") +
      "</td><td>" + avg("map_bag") + "</td><td>" + avg("map_fast") +
      "</td></tr>";
  }).join("");
  content.insertAdjacentHTML(
    "beforeend",
    '<section class="panel"><h3>Matching held-out identities</h3><p class="sub">Mean across seeds 42, 43 and 44. The gallery matcher ranks normal walks by their similarity to the query embedding. Rank-1 measures a correct first match. mAP summarises the ranking of genuine matches. With two gallery people, many architectures saturate these measures.</p><div class="scroll"><table><thead><tr><th>Embedding model</th><th>Rank-1 · bag</th><th>Rank-1 · fast</th><th>mAP · bag</th><th>mAP · fast</th></tr></thead><tbody>' +
      rows + "</tbody></table></div></section>",
  );
}
function protocols() {
  const groups = {
    bag: "Binary bag classification",
    ablations: "Retrieval ablations",
    experiments: "Optional retrieval models",
  };
  let sections = "";
  for (const [group, label] of Object.entries(groups)) {
    const rows = study.configured.filter((r) => r.group === group);
    sections += "<details><summary>" + label + " · " + rows.length +
      ' configurations</summary><p class="sub">' + esc(
        {
          bag:
            "Train on normal and bag walks. Excluding fast walks removes one obvious speed cue for the no-bag label.",
          ablations:
            "Change clip length, initialisation or the trainable encoder layers.",
          experiments:
            "Pose-based variants require a validated joint schema and importer. The other variants change the temporal architecture.",
        }[group],
      ) +
      '</p><div class="scroll"><table><thead><tr><th>Configuration file</th><th>Study status</th></tr></thead><tbody>' +
      rows.map((r) =>
        "<tr><td>" + esc(r.config) + "</td><td>" + esc(r.status) + "</td></tr>"
      ).join("") + "</tbody></table></div></details>";
  }
  content.insertAdjacentHTML(
    "beforeend",
    '<div class="grid">' +
      '<article class="panel"><h3>Indoor folds with outdoor training</h3><p>Pooled macro-F1 on the same indoor test walks. Both models scored lower when outdoor walks entered training.</p><table><thead><tr><th>Task</th><th>Model</th><th>Indoor only</th><th>Indoor + outdoor</th></tr></thead><tbody>' +
      study.outdoor.map(r => {
        const task = r.task === "pace_classification" ? "Pace" : "Three classes";
        const model = r.model === "C12_resnet_xlstm" ? "ResNet–xLSTM" : "ResNet–Transformer";
        return `<tr><td>${task}</td><td>${model}</td><td>${(100 * r.indoor).toFixed(1)}%</td><td>${(100 * r.mixed).toFixed(1)}%</td></tr>`;
      }).join("") + "</tbody></table></article>" +
      panel(
        "Classical speed retrieval · E17",
        "A separate protocol scores identity matching using apparent motion in the image. The archived 45 neural and image-control evaluations contain no measured E17 retrieval score.",
      ) + "</div>" + sections,
  );
}
function render() {
  state.page = Object.hasOwn(pageTitles, location.hash.slice(1))
    ? location.hash.slice(1)
    : "pilot";
  state.query = "";
  state.selected = null;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.hash === "#" + state.page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  const [title, sub] = pageTitles[state.page];
  content.innerHTML = '<div class="sectionHead"><h2>' + title + "</h2><p>" +
    sub + "</p></div>";
  if (state.page === "pilot" || state.page === "indoor") scoresPage();
  else if (state.page === "preparation") preparation();
  else if (state.page === "retrieval") retrieval();
  else protocols();
}
const pair = study.indoor.filter((r) =>
  r.id === "C09" && r.task === "condition_classification"
).sort((a, b) =>
  a.detector === b.detector ? 0 : a.detector === "retain_v3" ? -1 : 1
);
document.getElementById("hero-bars").innerHTML = pair.map((r) =>
  '<div class="heroBar"><span>' +
  (r.detector === "retain_v3" ? "v3 masks" : "v4 masks") + "</span>" +
  bar(r.macro_f1) + "<b>" + pct(r.macro_f1) + "</b></div>"
).join("");
window.addEventListener("hashchange", render);
render();
