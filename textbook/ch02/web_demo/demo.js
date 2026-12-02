"use strict";

/* The chapter's D-RAIN-12 fixture is embedded for opening this page offline. */
const rainCsv = `row,rain_here_30_mm,rain_neighbor_30_mm,humidity_pct,rain_next_60_mm
1,0.0,0.0,70,0.0
2,0.0,0.4,78,0.0
3,0.2,1.5,85,1.2
4,1.0,3.0,90,4.5
5,0.0,0.0,65,0.0
6,0.0,2.0,88,0.0
7,0.5,2.5,92,3.0
8,0.0,0.6,,0.3
9,0.0,1.8,87,2.0
10,0.0,0.0,72,0.0
11,0.3,2.2,89,2.4
12,0.0,0.6,80,0.0
`;
const $ = id => document.getElementById(id);
const format = (value, digits = 1) => value.toFixed(digits);
const data = rainCsv.trim().split("\n").slice(1).map(line => {
  const [id, own, near, rh, amount] = line.split(",");
  return { id: Number(id), own: Number(own), near: Number(near),
    rh: rh === "" ? null : Number(rh), amount: Number(amount) };
});
const train = data.slice(0, 8);
const validation = data.slice(8, 10);
const test = data.slice(10);
const observedHumidity = train.filter(row => row.rh !== null).map(row => row.rh).sort((a, b) => a - b);
const fill = observedHumidity[Math.floor(observedHumidity.length / 2)];
const thresholds = [0.5, 1.0, 1.5, 2.0, 2.5];
const isRain = row => Number(row.amount >= 0.1);

function classFor(row, threshold) {
  return Number(row.near >= threshold);
}

function predict(task, candidate, row) {
  if (task === "regression") return Number(candidate) * row.near;
  if (candidate === "A") return 0;
  if (candidate === "B2") return Number(row.near >= 0.5 && (row.rh ?? fill) >= 85);
  return classFor(row, fittedThreshold);
}

function errorCount(rows, predicted) {
  return rows.reduce((total, row) => total + Number(predicted(row) !== isRain(row)), 0);
}

const trainingLoss = thresholds.map(t => errorCount(train, row => classFor(row, t)));
const fittedThreshold = thresholds[trainingLoss.indexOf(Math.min(...trainingLoss))];
const options = {
  classification: [["A", "A · เงียบทุกครั้ง"], ["B", "B · ขีดแบ่งฝนเพื่อนบ้าน"],
    ["B2", "B2 · ฝนเพื่อนบ้านและความชื้น"]],
  regression: [["0.5", "a = 0.5"], ["1", "a = 1.0"], ["1.5", "a = 1.5"]],
};
const state = { locked: null };
const name = (task, candidate) => options[task].find(option => option[0] === candidate)[1];
const taskLabel = task => task === "classification" ? "จำแนกฝน" : "ถดถอยปริมาณฝน";
const classLabel = value => value ? "มีฝน" : "ไม่มีฝน";

function table(headers, rows, active = -1) {
  const head = headers.map(value => `<th scope="col">${value}</th>`).join("");
  const body = rows.map((row, index) => {
    const cells = row.map(value => `<td>${value}</td>`).join("");
    return `<tr${index === active ? ' class="chosen"' : ""}>${cells}</tr>`;
  }).join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function result(task, candidate, rows) {
  if (task === "classification") {
    const errors = errorCount(rows, row => predict(task, candidate, row));
    return `ผิด ${errors}/${rows.length}`;
  }
  const absoluteErrors = rows.map(row => Math.abs(row.amount - predict(task, candidate, row)));
  const mae = absoluteErrors.reduce((sum, value) => sum + value, 0) / rows.length;
  return `MAE ${format(mae, 3)} มม. (${rows.length} แถว)`;
}

function describePrediction(task, value) {
  return task === "classification" ? classLabel(value) : `${format(value, 2)} มม.`;
}

for (const button of document.querySelectorAll("[data-step]")) {
  button.addEventListener("click", () => {
    const step = button.dataset.step;
    for (const section of document.querySelectorAll(".step")) section.hidden = section.id !== step;
    for (const other of document.querySelectorAll("[data-step]")) other.removeAttribute("aria-current");
    button.setAttribute("aria-current", "step");
    $(`${step}-title`).focus();
  });
}

for (const field of [$("scene-prediction"), $("scene-action")]) {
  field.addEventListener("change", () => {
    $("reveal-scene").disabled = !$("scene-prediction").value || !$("scene-action").value;
    $("scene-result").hidden = true;
  });
}
$("reveal-scene").addEventListener("click", () => {
  $("scene-feedback").textContent =
    `คุณทาย “${$("scene-prediction").value}” และเลือก “${$("scene-action").value}”`;
  $("scene-result").hidden = false;
});

function renderRows(task, candidate) {
  const rows = data.map(row => {
    const subset = row.id <= 8 ? "ฝึก" : row.id <= 10 ? "ตรวจสอบ" : "ทดสอบ";
    const revealed = subset !== "ทดสอบ" || state.locked !== null;
    const observed = row.rh === null ? `ขาด · เติม ${fill}` : row.rh;
    const actual = revealed
      ? describePrediction(task, task === "classification" ? isRain(row) : row.amount)
      : "ยังไม่เปิด";
    const predicted = revealed ? describePrediction(task, predict(task, candidate, row)) : "ยังไม่เปิด";
    return [row.id, subset, format(row.own), format(row.near), observed, actual, predicted];
  });
  const target = task === "classification" ? "คลาสจริง" : "ฝนจริง (มม.)";
  $("row-table").innerHTML = table(
    ["แถว", "ชุดข้อมูล", "ฝนสถานีเรา (มม.)", "ฝนเพื่อนบ้าน (มม.)", "ความชื้น (%)", target, "คำทำนาย"],
    rows,
  );
}

function renderLockedReport() {
  if (!state.locked) return;
  const { task, candidate } = state.locked;
  const predictions = test.map(row => {
    const actual = task === "classification" ? isRain(row) : row.amount;
    return [row.id, describePrediction(task, actual),
      describePrediction(task, predict(task, candidate, row))];
  });
  $("locked-report").innerHTML = `<strong>รายงานที่ล็อกไว้ · ${taskLabel(task)} · ${name(task, candidate)}</strong>
    <p>${result(task, candidate, test)} บนชุดทดสอบ 2 แถว</p>
    ${table(["แถว", "ค่าจริง", "คำทำนาย"], predictions)}
    <p class="note">ข้อมูลสองแถวใช้ฝึกอ่านผล การเปลี่ยนตัวเลือกหลังเปิดผลเป็นการสำรวจชุดเดิม โหลดหน้าใหม่ก็ยังได้ชุดข้อมูลเดิม</p>`;
  $("locked-report").hidden = false;
}

function renderLab() {
  const task = $("task").value;
  const candidate = $("candidate").value;
  const isClass = task === "classification";
  $("learning-rule").textContent = isClass
    ? "กฎ B ใช้ฝนเพื่อนบ้านและเลือกขีดแบ่งที่ผิดน้อยที่สุดจากชุดฝึก กฎ B2 ใช้ความชื้นเพิ่มและกำหนดขีดแบ่งไว้ก่อน"
    : "กฎถดถอยทายฝนเป็น a × ฝนเพื่อนบ้าน เปรียบเทียบค่าความคลาดเคลื่อนสัมบูรณ์เฉลี่ย (MAE)";
  $("selection-note").textContent = isClass
    ? "B กับ B2 เสมอกันบนชุดตรวจสอบ ตามตัวอย่างในบทให้เลือก B เพราะใช้ feature น้อยกว่า"
    : "a = 1.0 มี MAE ต่ำสุดบนชุดตรวจสอบในตัวอย่างนี้";
  const candidates = options[task].map(([value, label]) =>
    [label, result(task, value, train), result(task, value, validation)]);
  $("candidates-table").innerHTML = table(
    ["ตัวเลือก", "ชุดฝึก", "ชุดตรวจสอบ"], candidates, options[task].findIndex(option => option[0] === candidate),
  );
  $("search-details").hidden = !isClass;
  $("median-fill").textContent = `${fill}%`;
  renderRows(task, candidate);
  $("new-result").hidden = true;

  const locked = state.locked;
  $("lock-test").disabled = locked !== null;
  $("lock-test").textContent = locked ? "เปิดผลทดสอบแล้ว" : "ล็อกตัวเลือกและเปิดชุดทดสอบ";
  const exploration = locked && (locked.task !== task || locked.candidate !== candidate);
  $("exploration-report").hidden = !exploration;
  if (exploration) $("exploration-report").innerHTML = `<strong>สำรวจบนชุดเดิม · ${name(task, candidate)}</strong>
    <p>${result(task, candidate, test)} การสำรวจนี้ไม่เปลี่ยนรายงานที่ล็อกไว้</p>`;
}

function switchTask() {
  const task = $("task").value;
  $("candidate").replaceChildren(...options[task].map(([value, label]) => new Option(label, value)));
  $("candidate").value = task === "classification" ? "B" : "1";
  renderLab();
}
$("threshold-search").innerHTML = table(["ขีดแบ่ง (มม.)", "จำนวนที่ผิด / 8"],
  thresholds.map((t, index) => [format(t), `${trainingLoss[index]}/8`]),
  thresholds.indexOf(fittedThreshold));
$("task").addEventListener("change", switchTask);
$("candidate").addEventListener("change", renderLab);
$("lock-test").addEventListener("click", () => {
  if (state.locked) return;
  state.locked = { task: $("task").value, candidate: $("candidate").value };
  renderLockedReport();
  renderLab();
});
$("predict-form").addEventListener("submit", event => {
  event.preventDefault();
  const rh = $("humidity").value === "" ? null : Number($("humidity").value);
  const row = { own: Number($("own-rain").value), near: Number($("near-rain").value), rh };
  const task = $("task").value;
  const candidate = $("candidate").value;
  const use = task === "regression" || candidate === "B" ? "ใช้ฝนเพื่อนบ้านเท่านั้น"
    : candidate === "B2" ? `ใช้ฝนเพื่อนบ้านและความชื้น ${rh === null ? `(เติม ${fill}% จากชุดฝึก)` : `${rh}%`}`
    : "ใช้กฎเงียบทุกครั้ง";
  const value = predict(task, candidate, row);
  $("new-result").textContent = `${name(task, candidate)} · ${describePrediction(task, value)} · ${use}`;
  $("new-result").hidden = false;
});
switchTask();

const referenceCounts = {
  model: { tp: 5, fn: 2, fp: 4, tn: 89 },
  quiet: { tp: 0, fn: 7, fp: 0, tn: 93 },
};
function metrics({ tp, fn, fp, tn }) {
  const total = tp + tn + fp + fn;
  return [
    ["Accuracy", tp + tn, total],
    ["Precision", tp, tp + fp],
    ["Recall", tp, tp + fn],
    ["Specificity", tn, tn + fp],
    ["F1", 2 * tp, 2 * tp + fp + fn],
  ];
}
const ratio = (value, total) => total > 0
  ? `${value}/${total} · ${format(value / total * 100, 1)}%`
  : `${value}/0 · นิยามไม่ได้`;

function renderRare() {
  const selected = $("rare-model").value;
  const { tp, fn, fp, tn } = referenceCounts[selected];
  $("confusion-table").innerHTML = table(["จริง ↓ / ทาย", "ไม่มีฝน", "มีฝน"],
    [["ไม่มีฝน", `${tn} · TN`, `${fp} · FP`], ["มีฝน", `${fn} · FN`, `${tp} · TP`]]);
  const both = metrics(referenceCounts.model).map(([metric, value, total], i) => {
    const [, quietValue, quietTotal] = metrics(referenceCounts.quiet)[i];
    return [metric, ratio(value, total), ratio(quietValue, quietTotal)];
  });
  const balanced = ({ tp, tn, fp, fn }) => (tp / (tp + fn) + tn / (tn + fp)) / 2;
  both.push(["Balanced accuracy",
    `${format(balanced(referenceCounts.model) * 100)}%`,
    `${format(balanced(referenceCounts.quiet) * 100)}%`]);
  $("comparison-table").innerHTML = table(["ตัววัด", "กฎเตือนฝน", "เงียบทุกครั้ง"], both);
}
$("rare-model").addEventListener("change", renderRare);
renderRare();

const rainScores = new Set([3, 6, 8, 9]);
const caseScores = Array.from({ length: 10 }, (_, score) => ({ score, rain: rainScores.has(score) }));
function countAt(threshold, dryMultiplier) {
  const counts = { tp: 0, fn: 0, fp: 0, tn: 0 };
  for (const row of caseScores) {
    const predictRain = row.score >= threshold;
    if (row.rain) counts[predictRain ? "tp" : "fn"] += 1;
    else counts[predictRain ? "fp" : "tn"] += dryMultiplier;
  }
  return counts;
}

function curveAt(threshold, dryMultiplier) {
  const counts = countAt(threshold, dryMultiplier);
  const { tp, fn, fp, tn } = counts;
  return { threshold, counts, recall: tp / (tp + fn), falsePositiveRate: fp / (fp + tn),
    precision: tp + fp > 0 ? tp / (tp + fp) : null };
}

function drawCurve(canvas, labels, points, selected, baseline) {
  const context = canvas.getContext("2d");
  const margins = { left: 52, top: 17, right: 15, bottom: 52 };
  const plotWidth = canvas.width - margins.left - margins.right;
  const plotHeight = canvas.height - margins.top - margins.bottom;
  const x = value => margins.left + value * plotWidth;
  const y = value => margins.top + (1 - value) * plotHeight;

  function stroke(points, color, dash = [], width = 1) {
    context.beginPath();
    context.strokeStyle = color;
    context.lineWidth = width;
    context.setLineDash(dash);
    for (const [i, [valueX, valueY]] of points.entries()) {
      if (i === 0) context.moveTo(x(valueX), y(valueY));
      else context.lineTo(x(valueX), y(valueY));
    }
    context.stroke();
    context.setLineDash([]);
  }

  context.clearRect(0, 0, canvas.width, canvas.height);
  context.font = "14px sans-serif";
  context.fillStyle = "#254755";
  context.textAlign = "center";
  for (const value of [0, 0.25, 0.5, 0.75, 1]) {
    stroke([[value, 0], [value, 1]], "#dbe5e7");
    stroke([[0, value], [1, value]], "#dbe5e7");
    context.fillText(String(value), x(value), y(0) + 21);
    context.fillText(String(value), x(0) - 21, y(value) + 4);
  }
  stroke([[0, 1], [0, 0], [1, 0]], "#35616f");
  stroke(baseline, "#9d6a49", [5, 4]);
  stroke(points, "#00756a", [], 2.5);
  context.beginPath();
  context.fillStyle = "#a04411";
  context.arc(x(selected[0]), y(selected[1]), 5, 0, 2 * Math.PI);
  context.fill();
  context.fillStyle = "#254755";
  context.fillText(labels[0], x(0.5), canvas.height - 9);
  context.save();
  context.translate(13, y(0.5));
  context.rotate(-Math.PI / 2);
  context.fillText(labels[1], 0, 0);
  context.restore();
}

function renderScore() {
  const threshold = Number($("score-threshold").value);
  const cost = Number($("fn-cost").value);
  const scale = Number($("dryness").value);
  const selected = curveAt(threshold, scale);
  $("threshold-value").textContent = format(threshold / 10);
  $("score-threshold").setAttribute("aria-valuetext", format(threshold / 10));
  $("scenario-note").textContent = scale === 1
    ? "ข้อมูลเตรียมไว้ · มีฝน 4 จาก 10 กรณี จุดสีส้มคือขีดแบ่งที่เลือก"
    : "จำลอง · เพิ่มน้ำหนักเฉพาะวันแห้งสิบเท่า มีฝน 4 จาก 64 กรณี ต้นทุนด้านล่างยังคิดจากชุดสิบกรณีเดิม";
  const costRows = [3, 5, 7].map(t => {
    const { fn, fp } = countAt(t, 1);
    return [format(t / 10), fn, fp, fn * cost + fp * 10];
  });
  $("cost-table").innerHTML = table(["ขีดแบ่ง · ชุดเดิม", "FN", "FP", "รวม (หน่วย)"],
    costRows, [3, 5, 7].indexOf(threshold));
  const { tp, fn, fp, tn } = selected.counts;
  const originalCounts = countAt(threshold, 1);
  const activeCost = originalCounts.fn * cost + originalCounts.fp * 10;
  $("chosen-metrics").innerHTML = table(["ผลที่ขีดแบ่งนี้", "ค่าคำนวณ"],
    [["TP / FN / FP / TN", `${tp} / ${fn} / ${fp} / ${tn}`],
      ["Accuracy", ratio(tp + tn, tp + tn + fp + fn)], ["Precision", ratio(tp, tp + fp)],
      ["Recall", ratio(tp, tp + fn)], ["ต้นทุนชุดสิบกรณี", `${activeCost} หน่วย`]]);
  const points = Array.from({ length: 10 }, (_, i) => curveAt(9 - i, scale));
  const roc = [[0, 0], ...points.map(p => [p.falsePositiveRate, p.recall])];
  const pr = [[0, 1], ...points.map(p => [p.recall, p.precision])];
  const prevalence = 4 / (4 + 6 * scale);
  drawCurve($("roc"), ["False positive rate", "Recall"], roc,
    [selected.falsePositiveRate, selected.recall], [[0, 0], [1, 1]]);
  const prSteps = [[0, 1]];
  for (let i = 1; i < pr.length; i++) {
    prSteps.push([pr[i - 1][0], pr[i][1]], pr[i]);
  }
  drawCurve($("pr"), ["Recall", "Precision"], prSteps,
    [selected.recall, selected.precision], [[0, prevalence], [1, prevalence]]);
  const auc = roc.slice(1).reduce((sum, point, i) =>
    sum + (point[0] - roc[i][0]) * (point[1] + roc[i][1]) / 2, 0);
  $("curve-table").innerHTML = `<p>AUC ${format(auc, 3)} · เส้นฐาน Precision ${format(prevalence * 100, 2)}%</p>`
    + table(["ขีดแบ่ง", "FPR", "Recall", "Precision"], points.map(p =>
      [format(p.threshold / 10), format(p.falsePositiveRate, 3), format(p.recall, 3), format(p.precision, 3)]),
    9 - threshold);
}

for (const id of ["score-threshold", "fn-cost", "dryness"]) {
  $(id).addEventListener(id === "score-threshold" ? "input" : "change", renderScore);
}
renderScore();
