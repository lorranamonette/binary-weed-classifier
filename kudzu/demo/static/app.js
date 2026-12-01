"use strict";

const COLORS = { kudzu: "#ff2d78", lookalike: "#ffb000" };
const OTHER_COLOR = "#00c2ff";
const SETTLE_MS = 250;
const MAX_WIDTH = 1280;

const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const listEl = document.getElementById("locations");
const statusEl = document.getElementById("status");
const creditEl = document.getElementById("credit");

let viewer;
let locations = [];
let boxes = [];        // {label, score, corners: [[yaw, pitch] x4]} in radians
let seq = 0;           // id of the newest request; older replies are dropped
let busy = false;
let lastScanned = null;
let lastView = null;
let stillSince = 0;

// Rectilinear projection, same model as Pannellum's equirectangular shader.
// view = {yaw, pitch, hfov} in radians; W, H is the image or canvas size.
function pixelToWorld(x, y, W, H, view) {
  const f = W / 2 / Math.tan(view.hfov / 2);
  const cx = x - W / 2, cy = H / 2 - y, cz = f;
  const sinP = Math.sin(view.pitch), cosP = Math.cos(view.pitch);
  const sinY = Math.sin(view.yaw), cosY = Math.cos(view.yaw);
  const Y = cy * cosP + cz * sinP, z1 = cz * cosP - cy * sinP;
  const X = cx * cosY + z1 * sinY, Z = z1 * cosY - cx * sinY;
  return [Math.atan2(X, Z), Math.atan2(Y, Math.hypot(X, Z))];
}

function worldToPixel(yaw, pitch, W, H, view) {
  const X = Math.cos(pitch) * Math.sin(yaw), Y = Math.sin(pitch), Z = Math.cos(pitch) * Math.cos(yaw);
  const sinP = Math.sin(view.pitch), cosP = Math.cos(view.pitch);
  const sinY = Math.sin(view.yaw), cosY = Math.cos(view.yaw);
  const cx = X * cosY - Z * sinY, z1 = X * sinY + Z * cosY;
  const cy = Y * cosP - z1 * sinP, cz = Y * sinP + z1 * cosP;
  if (cz <= 0) return null;
  const f = W / 2 / Math.tan(view.hfov / 2);
  return [W / 2 + f * cx / cz, H / 2 - f * cy / cz];
}

const rad = (deg) => deg * Math.PI / 180;

function currentView() {
  return { yaw: rad(viewer.getYaw()), pitch: rad(viewer.getPitch()), hfov: rad(viewer.getHfov()) };
}

function sameView(a, b) {
  return Math.abs(a.yaw - b.yaw) < 1e-4 && Math.abs(a.pitch - b.pitch) < 1e-4 && Math.abs(a.hfov - b.hfov) < 1e-4;
}

// The WebGL canvas is not kept between frames, so render the view again and
// read it back in the same call, then shrink it for the network.
async function capture(view) {
  const png = viewer.getRenderer().render(view.pitch, view.yaw, view.hfov, { returnImage: true });
  const img = new Image();
  img.src = png;
  await img.decode();
  const scale = Math.min(1, MAX_WIDTH / img.width);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(img.width * scale);
  canvas.height = Math.round(img.height * scale);
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}

async function scan() {
  const view = currentView();
  const id = ++seq;
  lastScanned = view;
  busy = true;
  statusEl.textContent = "scanning…";
  try {
    const body = await capture(view);
    const res = await fetch("/detect", { method: "POST", headers: { "Content-Type": "image/jpeg" }, body });
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const reply = await res.json();
    if (id !== seq) return;
    boxes = reply.boxes.map((b) => ({
      label: b.label,
      score: b.score,
      corners: [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]
        .map(([x, y]) => pixelToWorld(x, y, reply.width, reply.height, view)),
    }));
    const n = boxes.length;
    statusEl.textContent = `${n} box${n === 1 ? "" : "es"} · ${Math.round(reply.ms)} ms`;
  } catch (err) {
    if (id === seq) statusEl.textContent = `detection failed: ${err.message}`;
  } finally {
    busy = false;
  }
}

function draw(view) {
  const dpr = window.devicePixelRatio || 1;
  const W = overlay.clientWidth, H = overlay.clientHeight;
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) {
    overlay.width = Math.round(W * dpr);
    overlay.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.font = "bold 17px system-ui, sans-serif";
  ctx.textBaseline = "middle";

  for (const box of boxes) {
    const pts = box.corners.map(([yaw, pitch]) => worldToPixel(yaw, pitch, W, H, view));
    if (pts.some((p) => p === null)) continue;
    const color = COLORS[box.label] || OTHER_COLOR;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(...pts[0]);
    for (const p of pts.slice(1)) ctx.lineTo(...p);
    ctx.closePath();
    ctx.stroke();

    const text = `${box.label} ${Math.round(box.score * 100)}%`;
    const [x, y] = pts[0];
    const top = y >= 24 ? y - 24 : y;  // keep the label on screen at the top edge
    ctx.fillStyle = color;
    ctx.fillRect(x - 1.5, top, ctx.measureText(text).width + 10, 24);
    ctx.fillStyle = "#111";
    ctx.fillText(text, x + 3.5, top + 12);
  }
}

function tick(now) {
  requestAnimationFrame(tick);
  const view = currentView();
  if (!lastView || !sameView(view, lastView)) {
    lastView = view;
    stillSince = now;
  } else if (now - stillSince >= SETTLE_MS && !busy && viewer.isLoaded()
             && !(lastScanned && sameView(view, lastScanned))) {
    scan();
  }
  draw(view);
}

function showScene(id) {
  const loc = locations.find((l) => l.id === id);
  for (const li of listEl.children) li.classList.toggle("current", li.dataset.id === id);
  creditEl.textContent = loc.credit;
  statusEl.textContent = "loading…";
  boxes = [];
  lastScanned = null;
  seq++;
}

function start(list) {
  locations = list;
  const scenes = {};
  for (const loc of list) {
    // An ordinary photo has haov/vaov (the angles it covers); keep the view inside it.
    const narrow = loc.haov ? {
      haov: loc.haov, vaov: loc.vaov, hfov: loc.haov * 0.7, maxHfov: loc.haov,
      minYaw: -loc.haov / 2, maxYaw: loc.haov / 2, minPitch: -loc.vaov / 2, maxPitch: loc.vaov / 2,
    } : {};
    scenes[loc.id] = {
      type: "equirectangular", panorama: "/panos/" + encodeURI(loc.file),
      yaw: loc.yaw, pitch: loc.pitch, hfov: 100, autoLoad: true, ...narrow,
    };
    const li = document.createElement("li");
    li.textContent = loc.title;
    li.dataset.id = loc.id;
    li.onclick = () => viewer.loadScene(loc.id);
    listEl.appendChild(li);
  }

  viewer = pannellum.viewer("viewer", { default: { firstScene: list[0].id }, scenes });
  viewer.on("scenechange", showScene);
  viewer.on("load", () => {
    lastScanned = null;
    if (!busy) scan();
  });
  showScene(list[0].id);
  requestAnimationFrame(tick);
}

fetch("/locations")
  .then((res) => res.json())
  .then(start)
  .catch((err) => { statusEl.textContent = `could not load locations: ${err.message}`; });
