"""
Blender-Style Audio Toolchain Node Graph & Multi-Recipe Viewer (`graph.py`)
===========================================================================
Records an audio production pipeline as a declarative node graph (`nodes`, `edges`,
`recipes`, and optional per-node audio taps) and compiles a self-contained,
offline-ready, theme-aware interactive HTML viewer:
  - Pan/zoom Blender-style node canvas with color-coded category headers & SVG Bezier noodles
  - Typed signal sockets (`audio`, `f0`, `timemap`, `midi`, `sidechain`)
  - Click-to-Probe (headphone tap) on any node to audition intermediate audio mid-bar
  - Multi-Recipe A/B/C/D switcher with synced playhead, active-path highlighting,
    parameter override diffs, and per-recipe metrics (LUFS, crest, latency, sample rate)
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class NodeSpec:
    id: str
    category: str          # source | timing | rvc | instrument | fx | mix | master
    label: str
    engine: str
    x: int
    y: int
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    inputs: List[Tuple[str, str, str]] = field(default_factory=list)   # (port_id, label, sig_type)
    outputs: List[Tuple[str, str, str]] = field(default_factory=list)  # (port_id, label, sig_type)
    tap_audio_path: Optional[str] = None


@dataclass
class EdgeSpec:
    src: str
    src_port: str
    dst: str
    dst_port: str
    signal_type: str = "audio"  # audio | f0 | timemap | midi | sidechain


@dataclass
class RecipeSpec:
    id: str
    name: str
    subtitle: str
    badge: str
    active_nodes: List[str]
    overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # node_id -> {param: value}
    metrics: Dict[str, Any] = field(default_factory=dict)
    master_audio_path: Optional[str] = None
    node_tap_overrides: Dict[str, str] = field(default_factory=dict)    # node_id -> audio_path


def _encode_audio_data_uri(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    mime = "audio/mpeg" if ext == ".mp3" else ("audio/wav" if ext == ".wav" else "audio/ogg")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class ChainGraph:
    """Declarative audio pipeline graph builder & Blender-style HTML viewer exporter."""

    def __init__(self, title: str, subtitle: str = ""):
        self.title = title
        self.subtitle = subtitle
        self.nodes: List[NodeSpec] = []
        self.edges: List[EdgeSpec] = []
        self.recipes: List[RecipeSpec] = []

    def add_node(
        self,
        node_id: str,
        category: str,
        label: str,
        engine: str,
        x: int,
        y: int,
        params: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        inputs: Optional[List[Tuple[str, str, str]]] = None,
        outputs: Optional[List[Tuple[str, str, str]]] = None,
        tap_audio_path: Optional[str] = None,
    ) -> "ChainGraph":
        self.nodes.append(
            NodeSpec(
                id=node_id,
                category=category,
                label=label,
                engine=engine,
                x=x,
                y=y,
                params=params or {},
                metrics=metrics or {},
                inputs=inputs or [],
                outputs=outputs or [],
                tap_audio_path=tap_audio_path,
            )
        )
        return self

    def add_edge(
        self,
        src: str,
        src_port: str,
        dst: str,
        dst_port: str,
        signal_type: str = "audio",
    ) -> "ChainGraph":
        self.edges.append(EdgeSpec(src=src, src_port=src_port, dst=dst, dst_port=dst_port, signal_type=signal_type))
        return self

    def add_recipe(
        self,
        recipe_id: str,
        name: str,
        subtitle: str,
        badge: str,
        active_nodes: List[str],
        overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        master_audio_path: Optional[str] = None,
        node_tap_overrides: Optional[Dict[str, str]] = None,
    ) -> "ChainGraph":
        self.recipes.append(
            RecipeSpec(
                id=recipe_id,
                name=name,
                subtitle=subtitle,
                badge=badge,
                active_nodes=active_nodes,
                overrides=overrides or {},
                metrics=metrics or {},
                master_audio_path=master_audio_path,
                node_tap_overrides=node_tap_overrides or {},
            )
        )
        return self

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Export portable JSON metadata (no absolute local paths or binary blobs)."""
        return {
            "title": self.title,
            "subtitle": self.subtitle,
            "nodes": [
                {k: v for k, v in asdict(n).items() if k != "tap_audio_path"}
                for n in self.nodes
            ],
            "edges": [asdict(e) for e in self.edges],
            "recipes": [
                {k: v for k, v in asdict(r).items() if k not in ("master_audio_path", "node_tap_overrides")}
                for r in self.recipes
            ],
        }

    def save_json(self, out_path: str) -> str:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_metadata_dict(), f, indent=2)
        return out_path

    def render_html(self, out_html_path: str, default_recipe_idx: int = 0) -> str:
        """Compile a self-contained, theme-aware Blender-style interactive node graph HTML viewer."""
        audio_pool: Dict[str, str] = {}

        def register_audio(path: Optional[str]) -> Optional[str]:
            if not path or not os.path.exists(path):
                return None
            abs_p = os.path.abspath(path)
            if abs_p not in audio_pool:
                uri = _encode_audio_data_uri(abs_p)
                if uri is None:
                    return None
                audio_pool[abs_p] = f"a{len(audio_pool)}"
                audio_data[audio_pool[abs_p]] = uri
            return audio_pool[abs_p]

        audio_data: Dict[str, str] = {}
        nodes_payload = []
        for n in self.nodes:
            d = asdict(n)
            d["tap_key"] = register_audio(n.tap_audio_path)
            d.pop("tap_audio_path", None)
            nodes_payload.append(d)

        recipes_payload = []
        for r in self.recipes:
            d = asdict(r)
            d["master_key"] = register_audio(r.master_audio_path)
            d["tap_keys"] = {nid: register_audio(p) for nid, p in r.node_tap_overrides.items() if register_audio(p)}
            d.pop("master_audio_path", None)
            d.pop("node_tap_overrides", None)
            recipes_payload.append(d)

        payload = {
            "title": self.title,
            "subtitle": self.subtitle,
            "defaultRecipeIdx": min(default_recipe_idx, max(0, len(recipes_payload) - 1)),
            "nodes": nodes_payload,
            "edges": [asdict(e) for e in self.edges],
            "recipes": recipes_payload,
        }

        html = _VIEWER_TEMPLATE.replace("__GRAPH_JSON__", json.dumps(payload)).replace(
            "__AUDIO_JSON__", json.dumps(audio_data)
        )
        with open(out_html_path, "w", encoding="utf-8") as f:
            f.write(html)
        return out_html_path


_VIEWER_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Audio Toolchain Node Viewer</title>
<style>
  :root {
    --bg: transparent;
    --panel: color-mix(in srgb, Canvas 95%, CanvasText 5%);
    --canvas-bg: color-mix(in srgb, Canvas 92%, CanvasText 8%);
    --grid-dot: color-mix(in srgb, CanvasText 15%, transparent);
    --node-bg: color-mix(in srgb, Canvas 97%, CanvasText 3%);
    --border: color-mix(in srgb, CanvasText 16%, transparent);
    --text: CanvasText;
    --muted: color-mix(in srgb, CanvasText 62%, transparent);
    --cat-source: #10b981;
    --cat-timing: #0ea5e9;
    --cat-rvc: #a855f7;
    --cat-instrument: #f97316;
    --cat-fx: #ef4444;
    --cat-mix: #ec4899;
    --cat-master: #eab308;
    --sig-audio: #f59e0b;
    --sig-f0: #a855f7;
    --sig-timemap: #06b6d4;
    --sig-midi: #fb923c;
    --sig-sidechain: #f43f5e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 6px;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text);
  }
  .shell {
    border: 1px solid var(--border); border-radius: 14px;
    background: var(--panel); overflow: hidden; max-width: 100%;
  }
  .hdr {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; padding: 10px 14px;
    border-bottom: 1px solid var(--border);
  }
  .hdr-title { font-size: 14.5px; font-weight: 700; letter-spacing: 0.01em; }
  .hdr-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .toolbar { display: flex; gap: 6px; align-items: center; }
  .tbtn {
    font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 7px;
    border: 1px solid var(--border); background: transparent; color: var(--text);
    cursor: pointer;
  }
  .tbtn:hover { border-color: var(--cat-rvc); }

  /* Recipe Switcher Strip */
  .recipes {
    display: flex; gap: 6px; padding: 8px 12px; overflow-x: auto;
    border-bottom: 1px solid var(--border);
  }
  .rcp {
    flex: 1; min-width: 145px; text-align: left; padding: 7px 9px;
    border-radius: 9px; border: 1px solid var(--border);
    background: transparent; color: var(--text); cursor: pointer;
    transition: all 0.14s ease;
  }
  .rcp:hover { border-color: var(--cat-rvc); }
  .rcp.active {
    border-color: var(--cat-rvc);
    background: color-mix(in srgb, var(--cat-rvc) 14%, transparent);
  }
  .rcp-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .rcp-name { font-size: 12px; font-weight: 700; }
  .rcp-badge {
    font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
    background: color-mix(in srgb, var(--cat-rvc) 20%, transparent); color: var(--cat-rvc);
  }
  .rcp-sub { font-size: 10.5px; color: var(--muted); margin-top: 2px; }

  /* Blender-style Node Viewport */
  .viewport {
    position: relative; width: 100%; height: 370px; overflow: hidden;
    background-color: var(--canvas-bg);
    background-image: radial-gradient(var(--grid-dot) 1.2px, transparent 1.2px);
    background-size: 20px 20px;
    cursor: grab; user-select: none;
  }
  .viewport:active { cursor: grabbing; }
  .world {
    position: absolute; left: 0; top: 0; transform-origin: 0 0;
  }
  svg.wires {
    position: absolute; left: 0; top: 0; width: 2200px; height: 1000px;
    pointer-events: none; overflow: visible;
  }
  .wire { fill: none; stroke-width: 2.6; opacity: 0.9; transition: opacity 0.18s; }
  .wire.dim { opacity: 0.18; stroke-dasharray: 4 4; }

  .node {
    position: absolute; width: 205px; border-radius: 10px;
    background: var(--node-bg); border: 1.5px solid var(--border);
    box-shadow: 0 4px 14px rgba(0,0,0,0.14);
    transition: opacity 0.18s, border-color 0.15s, box-shadow 0.15s;
  }
  .node.dim { opacity: 0.30; filter: grayscale(0.5); }
  .node.probing {
    border-color: #10b981;
    box-shadow: 0 0 0 2px color-mix(in srgb, #10b981 45%, transparent), 0 6px 18px rgba(0,0,0,0.22);
  }
  .node.overridden { border-color: var(--cat-rvc); }
  .node-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 8px; border-radius: 8px 8px 0 0;
    color: #fff; font-size: 11.5px; font-weight: 700;
  }
  .node-eng { font-size: 9.5px; opacity: 0.88; font-weight: 500; }
  .node-body { padding: 6px 8px 7px; font-size: 10.5px; }
  .sockets { display: flex; justify-content: space-between; gap: 6px; margin-bottom: 5px; }
  .sock-col { display: flex; flex-direction: column; gap: 3px; }
  .sock-col.right { align-items: flex-end; }
  .sock { display: flex; align-items: center; gap: 4px; font-size: 10px; color: var(--muted); }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .params {
    border-top: 1px dashed var(--border); padding-top: 4px; margin-top: 4px;
    display: flex; flex-direction: column; gap: 2px;
  }
  .prow { display: flex; justify-content: space-between; gap: 6px; font-size: 10px; }
  .pkey { color: var(--muted); }
  .pval { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
  .pval.diff { color: var(--cat-rvc); }
  .tap-btn {
    margin-top: 6px; width: 100%; padding: 3px 6px; border-radius: 6px;
    border: 1px solid var(--border); background: transparent; color: var(--text);
    font-size: 10.5px; font-weight: 600; cursor: pointer;
  }
  .tap-btn:hover { border-color: #10b981; color: #10b981; }
  .node.probing .tap-btn {
    background: color-mix(in srgb, #10b981 18%, transparent);
    border-color: #10b981; color: #10b981;
  }

  /* Bottom Audio Transport + Active Probe Status */
  .dock {
    padding: 8px 14px 10px; border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 6px;
  }
  .dock-row {
    display: flex; align-items: center; justify-content: space-between;
    gap: 8px; flex-wrap: wrap; font-size: 11.5px;
  }
  .probe-pill {
    font-weight: 700; font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: color-mix(in srgb, #10b981 18%, transparent); color: #10b981;
  }
  .legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 10.5px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 4px; }
  audio { width: 100%; height: 36px; }
</style>
</head>
<body>
<div class="shell">
  <div class="hdr">
    <div>
      <div class="hdr-title" id="gTitle"></div>
      <div class="hdr-sub" id="gSub"></div>
    </div>
    <div class="toolbar">
      <button class="tbtn" onclick="zoomBy(1.15)">Zoom +</button>
      <button class="tbtn" onclick="zoomBy(0.87)">Zoom -</button>
      <button class="tbtn" onclick="fitView()">Fit Graph</button>
    </div>
  </div>

  <div class="recipes" id="recipesBar"></div>

  <div class="viewport" id="viewport">
    <div class="world" id="world">
      <svg class="wires" id="wiresSvg"></svg>
      <div id="nodesLayer"></div>
    </div>
  </div>

  <div class="dock">
    <div class="dock-row">
      <div><span class="probe-pill" id="probeLabel">Listening: Master</span></div>
      <div class="legend">
        <span class="leg-item"><span class="dot" style="background:var(--sig-audio)"></span>Audio</span>
        <span class="leg-item"><span class="dot" style="background:var(--sig-timemap)"></span>Timemap</span>
        <span class="leg-item"><span class="dot" style="background:var(--sig-f0)"></span>RMVPE F0</span>
        <span class="leg-item"><span class="dot" style="background:var(--sig-sidechain)"></span>Sidechain</span>
      </div>
    </div>
    <audio id="player" controls preload="metadata"></audio>
  </div>
</div>

<script>
const GRAPH = __GRAPH_JSON__;
const AUDIO = __AUDIO_JSON__;

const CAT_COLORS = {
  source: "var(--cat-source)",
  timing: "var(--cat-timing)",
  rvc: "var(--cat-rvc)",
  instrument: "var(--cat-instrument)",
  fx: "var(--cat-fx)",
  mix: "var(--cat-mix)",
  master: "var(--cat-master)",
};
const SIG_COLORS = {
  audio: "var(--sig-audio)",
  f0: "var(--sig-f0)",
  timemap: "var(--sig-timemap)",
  midi: "var(--sig-midi)",
  sidechain: "var(--sig-sidechain)",
};

document.getElementById("gTitle").textContent = GRAPH.title;
document.getElementById("gSub").textContent = GRAPH.subtitle;

let curRecipeIdx = GRAPH.defaultRecipeIdx || 0;
let probingNodeId = null; // null = recipe master
let scale = 0.72, panX = 16, panY = 16;

const viewport = document.getElementById("viewport");
const world = document.getElementById("world");
const wiresSvg = document.getElementById("wiresSvg");
const nodesLayer = document.getElementById("nodesLayer");
const recipesBar = document.getElementById("recipesBar");
const player = document.getElementById("player");
const probeLabel = document.getElementById("probeLabel");

function applyTransform() {
  world.style.transform = `translate(${panX}px, ${panY}px) scale(${scale})`;
}
function zoomBy(factor) {
  scale = Math.max(0.35, Math.min(1.5, scale * factor));
  applyTransform();
}
function fitView() {
  if (!GRAPH.nodes.length) return;
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  for (const n of GRAPH.nodes) {
    minX = Math.min(minX, n.x);
    minY = Math.min(minY, n.y);
    maxX = Math.max(maxX, n.x + 215);
    maxY = Math.max(maxY, n.y + 170);
  }
  const vw = viewport.clientWidth || 680;
  const vh = viewport.clientHeight || 370;
  const sx = (vw - 28) / Math.max(1, maxX - minX);
  const sy = (vh - 28) / Math.max(1, maxY - minY);
  scale = Math.max(0.35, Math.min(1.05, Math.min(sx, sy)));
  panX = Math.round((vw - (maxX - minX) * scale) / 2 - minX * scale);
  panY = Math.round((vh - (maxY - minY) * scale) / 2 - minY * scale);
  applyTransform();
}

// Drag-to-pan & wheel-to-zoom
let dragging = false, lx = 0, ly = 0;
viewport.addEventListener("mousedown", (e) => {
  if (e.target.closest("button")) return;
  dragging = true; lx = e.clientX; ly = e.clientY;
});
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  panX += e.clientX - lx; panY += e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  applyTransform();
});
viewport.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoomBy(e.deltaY < 0 ? 1.08 : 0.92);
}, { passive: false });

function switchAudioKey(audioKey, labelText) {
  if (!audioKey || !AUDIO[audioKey]) return;
  const t = player.currentTime;
  const wasPlaying = !player.paused;
  probeLabel.textContent = labelText;
  if (player.src === AUDIO[audioKey]) return;
  player.src = AUDIO[audioKey];
  player.addEventListener("loadedmetadata", () => {
    player.currentTime = Math.min(t, player.duration || t);
    if (wasPlaying) player.play();
  }, { once: true });
}

function getTapKey(node, recipe) {
  if (recipe && recipe.tap_keys && recipe.tap_keys[node.id]) return recipe.tap_keys[node.id];
  return node.tap_key || null;
}

function renderRecipes() {
  recipesBar.innerHTML = "";
  GRAPH.recipes.forEach((r, idx) => {
    const b = document.createElement("button");
    b.className = "rcp" + (idx === curRecipeIdx ? " active" : "");
    b.onclick = () => {
      curRecipeIdx = idx;
      probingNodeId = null;
      renderAll();
      if (r.master_key) switchAudioKey(r.master_key, `Listening: ${r.name} (Master)`);
    };
    b.innerHTML = `
      <div class="rcp-top">
        <span class="rcp-name">${r.name}</span>
        <span class="rcp-badge">${r.badge}</span>
      </div>
      <div class="rcp-sub">${r.subtitle}</div>
    `;
    recipesBar.appendChild(b);
  });
}

function renderNodesAndWires() {
  const recipe = GRAPH.recipes[curRecipeIdx];
  const activeSet = new Set(recipe ? recipe.active_nodes : GRAPH.nodes.map(n => n.id));
  const overrides = (recipe && recipe.overrides) || {};

  nodesLayer.innerHTML = "";
  const nodeMap = {};

  for (const n of GRAPH.nodes) {
    nodeMap[n.id] = n;
    const isActive = activeSet.has(n.id);
    const ov = overrides[n.id] || {};
    const mergedParams = Object.assign({}, n.params, ov);
    const tapKey = getTapKey(n, recipe);
    const isProbing = (probingNodeId === n.id) || (probingNodeId === null && n.category === "master");

    const el = document.createElement("div");
    el.className = "node" + (isActive ? "" : " dim") + (isProbing ? " probing" : "") + (Object.keys(ov).length ? " overridden" : "");
    el.style.left = n.x + "px";
    el.style.top = n.y + "px";
    el.id = "node_" + n.id;

    const inHtml = (n.inputs || []).map(([pid, lbl, st]) =>
      `<div class="sock"><span class="dot" style="background:${SIG_COLORS[st] || '#aaa'}"></span><span>${lbl}</span></div>`
    ).join("");
    const outHtml = (n.outputs || []).map(([pid, lbl, st]) =>
      `<div class="sock"><span>${lbl}</span><span class="dot" style="background:${SIG_COLORS[st] || '#aaa'}"></span></div>`
    ).join("");
    const paramsHtml = Object.entries(mergedParams).map(([k, v]) => {
      const isDiff = Object.prototype.hasOwnProperty.call(ov, k);
      return `<div class="prow"><span class="pkey">${k}</span><span class="pval${isDiff ? ' diff' : ''}">${v}</span></div>`;
    }).join("");

    const tapBtnHtml = tapKey
      ? `<button class="tap-btn" onclick="probeNode('${n.id}')">${isProbing ? '● Auditioning Tap' : '🎧 Probe Node Audio'}</button>`
      : "";

    el.innerHTML = `
      <div class="node-hdr" style="background:${CAT_COLORS[n.category] || '#64748b'}">
        <span>${n.label}</span>
        <span class="node-eng">${n.engine}</span>
      </div>
      <div class="node-body">
        <div class="sockets">
          <div class="sock-col">${inHtml}</div>
          <div class="sock-col right">${outHtml}</div>
        </div>
        ${paramsHtml ? `<div class="params">${paramsHtml}</div>` : ""}
        ${tapBtnHtml}
      </div>
    `;
    nodesLayer.appendChild(el);
  }

  // Draw SVG Cubic Bezier Wires between nodes
  wiresSvg.innerHTML = "";
  for (const e of GRAPH.edges) {
    const src = nodeMap[e.src], dst = nodeMap[e.dst];
    if (!src || !dst) continue;
    const x1 = src.x + 205;
    const y1 = src.y + 42 + Math.max(0, (src.outputs || []).findIndex(o => o[0] === e.src_port)) * 16;
    const x2 = dst.x;
    const y2 = dst.y + 42 + Math.max(0, (dst.inputs || []).findIndex(i => i[0] === e.dst_port)) * 16;
    const dx = Math.max(45, Math.abs(x2 - x1) * 0.45);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`);
    const activeEdge = activeSet.has(e.src) && activeSet.has(e.dst);
    path.setAttribute("class", "wire" + (activeEdge ? "" : " dim"));
    path.setAttribute("stroke", SIG_COLORS[e.signal_type] || "#999");
    wiresSvg.appendChild(path);
  }
}

window.probeNode = function(nodeId) {
  const recipe = GRAPH.recipes[curRecipeIdx];
  const node = GRAPH.nodes.find(n => n.id === nodeId);
  if (!node) return;
  const key = getTapKey(node, recipe);
  if (!key) return;
  probingNodeId = nodeId;
  renderNodesAndWires();
  switchAudioKey(key, `Probing Node: ${node.label} (${recipe ? recipe.name : 'Graph'})`);
};

function renderAll() {
  renderRecipes();
  renderNodesAndWires();
}

renderAll();
fitView();
const initRcp = GRAPH.recipes[curRecipeIdx];
if (initRcp && initRcp.master_key) {
  switchAudioKey(initRcp.master_key, `Listening: ${initRcp.name} (Master)`);
}
window.addEventListener("themechange", () => {});
</script>
</body>
</html>
"""
