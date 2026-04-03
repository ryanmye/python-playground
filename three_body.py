"""
N-Body Problem Simulator — Panda3D  (up to 8 bodies)
=====================================================
Controls:
  W/A/S/D             : fly camera forward / left / back / right
  Q / E               : fly camera up / down
  Arrow keys          : orbit camera around centre of mass
  Mouse drag (LMB)    : orbit camera
  Mouse drag (RMB)    : pan camera
  Mouse wheel         : zoom
  R                   : reset to current preset
  1/2/3               : switch presets (Figure-8 / Lagrange / Random)
  Space               : pause / resume
  +/-                 : speed up / slow down simulation
  F1                  : toggle trajectory trails
  F2                  : toggle UI panel
  Escape              : quit
"""

import math
import random
import sys
from copy import deepcopy

from direct.gui.DirectGui import (
    DirectButton,
    DirectFrame,
    DirectLabel,
    DirectSlider,
)
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    LPoint2f,
    LPoint3f,
    LVecBase4f,
    NodePath,
    PointLight,
    TextNode,
    Vec3,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
G          = 1.0
EPSILON    = 0.5
DT_BASE    = 0.005
TRAIL_LEN  = 600
MAX_BODIES = 8
CAM_SPEED           = 6.0    # world-units per second at unit zoom-dist
TOP_DOWN_MAX_HEIGHT = 200.0  # maximum height for top-down camera
LAUNCH_DRAG_SCALE   = 18.0  # world-units of impulse per NDC unit of drag
LAUNCH_MAX_SPEED    = 12.0  # cap on launch impulse

def make_sphere(lat=32, lon=32):
    """Procedural smooth unit-sphere with per-vertex normals."""
    fmt = GeomVertexFormat.getV3n3()
    vdata = GeomVertexData("sphere", fmt, Geom.UHStatic)
    vdata.setNumRows((lat + 1) * (lon + 1))
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    for i in range(lat + 1):
        phi = math.pi * i / lat
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(lon + 1):
            theta = 2 * math.pi * j / lon
            x = sp * math.cos(theta)
            y = sp * math.sin(theta)
            z = cp
            vw.addData3(x, y, z)
            nw.addData3(x, y, z)
    tris = GeomTriangles(Geom.UHStatic)
    for i in range(lat):
        for j in range(lon):
            a = i * (lon + 1) + j
            b, c, d = a + 1, a + lon + 1, a + lon + 2
            tris.addVertices(a, c, b)
            tris.addVertices(b, c, d)
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("sphere")
    node.addGeom(geom)
    return NodePath(node)


BODY_COLORS = [
    (1.0, 0.40, 0.20),   # orange-red
    (0.30, 0.70, 1.00),  # sky-blue
    (0.40, 1.00, 0.40),  # green
    (1.00, 0.90, 0.20),  # yellow
    (1.00, 0.40, 0.90),  # magenta
    (0.40, 1.00, 0.90),  # cyan
    (1.00, 0.70, 0.30),  # amber
    (0.80, 0.50, 1.00),  # violet
]


# ---------------------------------------------------------------------------
# Physics helpers
# ---------------------------------------------------------------------------

def _acc(bodies, idx):
    bi = bodies[idx]
    ax = ay = az = 0.0
    xi, yi, zi = bi["pos"]
    for j, bj in enumerate(bodies):
        if j == idx:
            continue
        dx = bj["pos"][0] - xi
        dy = bj["pos"][1] - yi
        dz = bj["pos"][2] - zi
        dist2 = dx*dx + dy*dy + dz*dz + EPSILON*EPSILON
        fac = G * bj["mass"] * (dist2 ** -1.5)
        ax += fac * dx
        ay += fac * dy
        az += fac * dz
    return (ax, ay, az)


def rk4_step(bodies, dt):
    n = len(bodies)

    def deriv(state):
        tmp = deepcopy(bodies)
        for i in range(n):
            tmp[i]["pos"] = list(state[i][0])
            tmp[i]["vel"] = list(state[i][1])
        return [(state[i][1], _acc(tmp, i)) for i in range(n)]

    def add_state(s, ds, h):
        return [
            (
                tuple(s[i][0][k] + ds[i][0][k] * h for k in range(3)),
                tuple(s[i][1][k] + ds[i][1][k] * h for k in range(3)),
            )
            for i in range(n)
        ]

    s0 = [(tuple(b["pos"]), tuple(b["vel"])) for b in bodies]
    k1 = deriv(s0)
    k2 = deriv(add_state(s0, k1, dt / 2))
    k3 = deriv(add_state(s0, k2, dt / 2))
    k4 = deriv(add_state(s0, k3, dt))

    for i in range(n):
        for k in range(3):
            bodies[i]["pos"][k] = s0[i][0][k] + (k1[i][0][k] + 2*k2[i][0][k] + 2*k3[i][0][k] + k4[i][0][k]) * dt / 6
            bodies[i]["vel"][k] = s0[i][1][k] + (k1[i][1][k] + 2*k2[i][1][k] + 2*k3[i][1][k] + k4[i][1][k]) * dt / 6


# ---------------------------------------------------------------------------
# Collision detection / merge
# ---------------------------------------------------------------------------

def check_and_merge(bodies):
    """
    Check all pairs for overlap (dist < r_i + r_j).
    On contact: merge into one body using conservation of momentum.
    Returns (merged: bool, set of surviving indices that absorbed another body).
    """
    survivors = set()
    merged = False
    i = 0
    while i < len(bodies):
        j = i + 1
        while j < len(bodies):
            bi, bj = bodies[i], bodies[j]
            ri = mass_to_radius(bi["mass"])
            rj = mass_to_radius(bj["mass"])
            dx = bj["pos"][0] - bi["pos"][0]
            dy = bj["pos"][1] - bi["pos"][1]
            dz = bj["pos"][2] - bi["pos"][2]
            if dx*dx + dy*dy + dz*dz < (ri + rj) ** 2:
                m = bi["mass"] + bj["mass"]
                bodies[i] = {
                    "mass": m,
                    "pos":  [(bi["mass"]*bi["pos"][k] + bj["mass"]*bj["pos"][k]) / m for k in range(3)],
                    "vel":  [(bi["mass"]*bi["vel"][k] + bj["mass"]*bj["vel"][k]) / m for k in range(3)],
                    "color": tuple((bi["color"][c]*bi["mass"] + bj["color"][c]*bj["mass"]) / m for c in range(3)),
                }
                bodies.pop(j)
                survivors.add(i)
                merged = True
                # don't increment j — list shrunk, recheck same j slot
            else:
                j += 1
        i += 1
    return merged, survivors


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def preset_figure8():
    # Classic figure-8 choreography scaled out so bodies start well separated.
    # Kepler scaling: positions * s, velocities * 1/sqrt(s). Using s=4.
    s = 4.0
    vs = 1.0 / math.sqrt(s)
    v = 0.93240737 * vs
    wy = 0.86473146 * vs
    return [
        {"mass": 1.0, "pos": [-0.97000436 * s,  0.24308753 * s, 0.0], "vel": [ v/2,  wy/2, 0.0]},
        {"mass": 1.0, "pos": [ 0.97000436 * s, -0.24308753 * s, 0.0], "vel": [ v/2,  wy/2, 0.0]},
        {"mass": 1.0, "pos": [0.0, 0.0, 0.0],                          "vel": [-v,   -wy,   0.0]},
    ]


def preset_lagrange():
    r = 7.0   # circumradius (center to vertex)
    # Correct Lagrange equilateral solution for 3 equal masses:
    # Net centripetal force per body = G*m^2*sqrt(3)/L^2, L = r*sqrt(3)
    # => omega^2 = G*m / (r^3 * sqrt(3))  => v = omega * r = sqrt(G*m / (r*sqrt(3)))
    v_circ = math.sqrt(G / (r * math.sqrt(3.0)))
    bodies = []
    for i in range(3):
        a = i * 2 * math.pi / 3
        bodies.append({
            "mass": 1.0,
            "pos":  [r * math.cos(a), r * math.sin(a), 0.0],
            "vel":  [-v_circ * math.sin(a), v_circ * math.cos(a), 0.0],
        })
    return bodies


def preset_random():
    random.seed(42)
    bodies = []
    for _ in range(3):
        bodies.append({
            "mass": random.uniform(0.5, 2.0),
            "pos":  [random.uniform(-7, 7), random.uniform(-7, 7), random.uniform(-2, 2)],
            "vel":  [random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2), random.uniform(-0.05, 0.05)],
        })
    return bodies


PRESETS      = [preset_figure8, preset_lagrange, preset_random]
PRESET_NAMES = ["Figure-8", "Lagrange", "Random"]


def mass_to_radius(mass):
    return max(0.08, 0.25 * (mass ** (1.0 / 3.0)))


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

class NBodySim(ShowBase):

    def __init__(self):
        ShowBase.__init__(self)
        self.disableMouse()
        self.setBackgroundColor(0.02, 0.02, 0.05, 1)

        # Simulation state
        self.paused      = False
        self.speed_mult  = 1.0
        self.show_trails = True
        self.show_ui     = True
        self.preset_idx  = 0
        self.bodies      = []
        self.star_nodes  = []
        self.trail_nodes = []
        self.trail_hist  = []
        self.glow_nodes  = []
        self._star_lights  = []   # PointLight NodePaths to remove on rebuild
        self.collisions_on = True
        self._merge_flash  = {}   # {body_idx: remaining_seconds}

        # Click-and-launch state
        self._launch_idx        = None   # body index being grabbed
        self._launch_mx0        = 0.0    # mouse X at grab moment (NDC)
        self._launch_my0        = 0.0    # mouse Y at grab moment (NDC)
        self._launch_was_paused = False  # restore pause state on release
        self._launch_impulse    = Vec3(0, 0, 0)  # cached impulse vector
        self._launch_indicator  = None   # NodePath for arrow

        # Camera orbit state
        self.cam_dist    = 18.0
        self.cam_heading = 0.0
        self.cam_pitch   = -25.0
        self.cam_target  = Vec3(0, 0, 0)
        self._mouse_last = None
        self._mouse_btn  = None

        # Top-down overview camera
        self.top_down       = False
        self.top_pan_offset = Vec3(0, 0, 0)  # manual pan from CoM
        self.top_zoom_delta = 0.0             # manual zoom offset (+ = closer)
        self._td_smooth_height = 30.0         # displayed height (exponentially smoothed)
        self.td_heading   = 0.0              # orbit heading in overview mode
        self.td_elevation = 90.0             # elevation: 90=overhead, lower=tilted
        self._td_smooth_com = Vec3(0, 0, 0)  # exponentially-smoothed CoM for overview

        # Camera transition state (orbit ↔ top-down)
        # None when idle, dict when animating
        self._cam_trans = None

        # WASD + arrow key map
        self._keys = {k: False for k in ("w", "s", "a", "d", "q", "e",
                                         "arrow_left", "arrow_right",
                                         "arrow_up", "arrow_down")}

        self._setup_lighting()
        self._setup_starfield()
        self._load_preset(0)
        self._build_ui()
        self._update_camera()

        # --- bindings ---
        self.accept("wheel_up",   self._zoom, [+2.0])
        self.accept("wheel_down", self._zoom, [-2.0])
        self.accept("mouse1",     self._mouse_dn, [1])
        self.accept("mouse3",     self._mouse_dn, [3])
        self.accept("mouse1-up",  self._mouse_up)
        self.accept("mouse3-up",  self._mouse_up)
        self.accept("space",      self._toggle_pause)
        self.accept("r",          self._reset)
        self.accept("1",          self._load_preset, [0])
        self.accept("2",          self._load_preset, [1])
        self.accept("3",          self._load_preset, [2])
        self.accept("+",          self._change_speed, [+0.5])
        self.accept("=",          self._change_speed, [+0.5])
        self.accept("-",          self._change_speed, [-0.5])
        self.accept("f1",         self._toggle_trails)
        self.accept("f2",         self._toggle_ui)
        self.accept("escape",     sys.exit)
        self.accept("f",          self._toggle_fullscreen)
        self.accept("c",          self._toggle_collisions)
        self.accept("t",          self._toggle_top_down)

        for key in self._keys:
            self.accept(key,       self._set_key, [key, True])
            self.accept(key + "-up", self._set_key, [key, False])

        self.taskMgr.add(self._camera_task,  "camera")
        self.taskMgr.add(self._physics_task, "physics")

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def _setup_lighting(self):
        al = AmbientLight("ambient")
        al.setColor(LVecBase4f(0.15, 0.15, 0.22, 1))
        self.render.setLight(self.render.attachNewNode(al))

        dl = DirectionalLight("dir")
        dl.setColor(LVecBase4f(0.6, 0.6, 0.7, 1))
        dlnp = self.render.attachNewNode(dl)
        dlnp.setHpr(45, -60, 0)
        self.render.setLight(dlnp)

    @staticmethod
    def _make_stars_3d(rng, count, spread, dot_size, b_lo, b_hi):
        """Build a LineSegs 3D starfield scattered in a sphere of radius `spread`."""
        ls = LineSegs()
        ls.setThickness(dot_size)
        for _ in range(count):
            theta = rng.uniform(0, 2 * math.pi)
            phi   = math.acos(rng.uniform(-1, 1))
            r     = spread * (rng.uniform(0.3, 1.0) ** 0.5)
            x = r * math.sin(phi) * math.cos(theta)
            y = r * math.sin(phi) * math.sin(theta)
            z = r * math.cos(phi)
            b = rng.uniform(b_lo, b_hi)
            tint = rng.uniform(-0.08, 0.08)
            ls.setColor(b - tint, b, b + tint, 1)
            ls.moveTo(x, y, z)
            ls.drawTo(x + dot_size * 0.01, y, z)
        return ls

    @staticmethod
    def _make_stars_flat(rng, count, spread, dot_size, b_lo, b_hi):
        """Build a LineSegs flat (X/Y) starfield at Z=-3."""
        ls = LineSegs()
        ls.setThickness(dot_size)
        for _ in range(count):
            x = rng.uniform(-spread, spread)
            y = rng.uniform(-spread, spread)
            b = rng.uniform(b_lo, b_hi)
            tint = rng.uniform(-0.10, 0.10)
            r_v  = max(0.0, min(1.0, b - tint))
            bl_v = max(0.0, min(1.0, b + tint))
            ls.setColor(r_v, b, bl_v, 1)
            ls.moveTo(x, y, -3.0)
            ls.drawTo(x + dot_size * 0.015, y, -3.0)
        return ls

    def _setup_starfield(self):
        def attach(ls):
            np_ = self.render.attachNewNode(ls.create())
            np_.setLightOff()
            np_.hide()
            return np_

        # ------------------------------------------------------------------
        # Orbit LOD layers  (NodePath, max cam_dist to be visible)
        # All seeded — always the same star map.
        # ------------------------------------------------------------------
        self._orbit_lod = [
            # (node, max_dist)   dist=inf → always on
            (attach(self._make_stars_3d(random.Random(7),   1200, 90,  1.5, 0.40, 1.00)), math.inf),
            (attach(self._make_stars_3d(random.Random(17),  2500, 45,  1.5, 0.30, 0.75)), 40.0),
            (attach(self._make_stars_3d(random.Random(27),  4000, 18,  1.5, 0.22, 0.60)), 15.0),
            (attach(self._make_stars_3d(random.Random(37),  6000,  7,  1.5, 0.15, 0.45)),  6.0),
        ]
        # Show layer 0 immediately (orbit is the default mode)
        self._orbit_lod[0][0].show()

        # ------------------------------------------------------------------
        # Top-down LOD layers  (NodePath, max camera height to be visible)
        # ------------------------------------------------------------------
        rng0 = random.Random(99)
        # Layer 0: base wide map — always shown in TD mode
        ls0 = self._make_stars_flat(rng0, 5000, 400, 1.5, 0.28, 0.65)
        # Add medium + bright stars to same geometry for base layer
        for _ in range(800):
            x = rng0.uniform(-400, 400); y = rng0.uniform(-400, 400)
            b = rng0.uniform(0.55, 0.85); t = rng0.uniform(-0.12, 0.12)
            ls0.setThickness(2.0)
            ls0.setColor(max(0,b-t), b, min(1,b+t), 1)
            ls0.moveTo(x, y, -3.0); ls0.drawTo(x + 0.07, y, -3.0)
        for _ in range(150):
            x = rng0.uniform(-400, 400); y = rng0.uniform(-400, 400)
            b = rng0.uniform(0.80, 1.0)
            rt = rng0.uniform(0.75,1.0); gt = rng0.uniform(0.75,1.0); bt_ = rng0.uniform(0.75,1.0)
            ls0.setThickness(3.0)
            ls0.setColor(b*rt, b*gt, b*bt_, 1)
            ls0.moveTo(x, y, -3.0); ls0.drawTo(x + 0.12, y, -3.0)

        self._td_lod = [
            # (node, max_height)
            (attach(ls0),                                                                   math.inf),
            (attach(self._make_stars_flat(random.Random(111), 4000, 120, 1.5, 0.20, 0.55)), 85.0),
            (attach(self._make_stars_flat(random.Random(222), 6000,  40, 1.5, 0.15, 0.42)), 32.0),
            (attach(self._make_stars_flat(random.Random(333), 9000,  14, 1.5, 0.12, 0.35)), 13.0),
        ]

    # ------------------------------------------------------------------
    # Preset / body management
    # ------------------------------------------------------------------

    def _load_preset(self, idx):
        self.preset_idx = idx
        raw = PRESETS[idx]()
        self.bodies = [
            {
                "mass":  d["mass"],
                "pos":   list(d["pos"]),
                "vel":   list(d["vel"]),
                "color": BODY_COLORS[i % len(BODY_COLORS)],
            }
            for i, d in enumerate(raw)
        ]
        self._rebuild_scene()
        if hasattr(self, "_ui_built"):
            self._build_ui()

    def _reset(self):
        if self.top_down:
            self.top_pan_offset = Vec3(0, 0, 0)
            self.top_zoom_delta = 0.0
            self.td_heading   = self.cam_heading
            self.td_elevation = 90.0
        else:
            self._load_preset(self.preset_idx)

    def _add_body(self):
        if len(self.bodies) >= MAX_BODIES:
            return
        # Spawn near centre-of-mass with average velocity
        n = len(self.bodies)
        cx = sum(b["pos"][0] for b in self.bodies) / n
        cy = sum(b["pos"][1] for b in self.bodies) / n
        cz = sum(b["pos"][2] for b in self.bodies) / n
        avg_vx = sum(b["vel"][0] for b in self.bodies) / n
        avg_vy = sum(b["vel"][1] for b in self.bodies) / n
        avg_vz = sum(b["vel"][2] for b in self.bodies) / n
        rng = random.Random()   # unseeded — different each call
        spread = 2.0
        new_body = {
            "mass":  1.0,
            "pos":   [cx + rng.uniform(-spread, spread),
                      cy + rng.uniform(-spread, spread),
                      cz + rng.uniform(-spread * 0.3, spread * 0.3)],
            "vel":   [avg_vx + rng.uniform(-0.2, 0.2),
                      avg_vy + rng.uniform(-0.2, 0.2),
                      avg_vz],
            "color": BODY_COLORS[len(self.bodies) % len(BODY_COLORS)],
        }
        self.bodies.append(new_body)
        self._rebuild_scene()
        self._build_ui()

    def _remove_body(self, idx):
        if len(self.bodies) <= 1:
            return
        self.bodies.pop(idx)
        self._rebuild_scene()
        self._build_ui()

    def _rebuild_scene(self):
        # Remove old star lights from render
        for plnp in self._star_lights:
            self.render.clearLight(plnp)
            plnp.removeNode()
        self._star_lights = []

        for np_ in self.star_nodes:
            np_.removeNode()
        for np_ in self.glow_nodes:
            np_.removeNode()
        for np_ in self.trail_nodes:
            np_.removeNode()

        self.star_nodes  = []
        self.glow_nodes  = []
        self.trail_nodes = []
        self.trail_hist  = [[] for _ in self.bodies]

        for i, b in enumerate(self.bodies):
            r, g, bl = b["color"]
            rad = mass_to_radius(b["mass"])

            sphere = make_sphere()
            sphere.setScale(rad)
            sphere.setColor(LVecBase4f(r, g, bl, 1))
            sphere.setPos(*b["pos"])
            sphere.reparentTo(self.render)
            self.star_nodes.append(sphere)

            pl = PointLight(f"pl_{i}")
            pl.setColor(LVecBase4f(r * 1.5, g * 1.5, bl * 1.5, 1))
            pl.setAttenuation((0.5, 0.0, 0.05))
            plnp = sphere.attachNewNode(pl)
            self.render.setLight(plnp)
            self._star_lights.append(plnp)

            glow = make_sphere(lat=16, lon=16)
            glow.setScale(2.2)          # relative to parent sphere
            glow.setColor(LVecBase4f(r, g, bl, 0.18))
            glow.setTransparency(1)
            glow.setLightOff()
            glow.setDepthWrite(False)
            glow.reparentTo(sphere)
            self.glow_nodes.append(glow)

            trail_np = self.render.attachNewNode(f"trail_{i}")
            trail_np.setLightOff()
            self.trail_nodes.append(trail_np)

    # ------------------------------------------------------------------
    # Trails
    # ------------------------------------------------------------------

    def _update_trails(self):
        for i, b in enumerate(self.bodies):
            hist = self.trail_hist[i]
            hist.append(Vec3(*b["pos"]))
            if len(hist) > TRAIL_LEN:
                hist.pop(0)

            self.trail_nodes[i].node().removeAllChildren()
            if not self.show_trails or len(hist) < 2:
                continue

            ls = LineSegs()
            ls.setThickness(1.5)
            r, g, bl = b["color"]
            total = len(hist)
            for j in range(1, total):
                a = j / total
                ls.setColor(r * a, g * a, bl * a, a)
                if j == 1:
                    ls.moveTo(hist[j - 1])
                ls.drawTo(hist[j])
            self.trail_nodes[i].attachNewNode(ls.create())

    # ------------------------------------------------------------------
    # Physics task
    # ------------------------------------------------------------------

    def _physics_task(self, task):
        if self.paused:
            return task.cont

        dt = DT_BASE * self.speed_mult
        sub = max(1, int(self.speed_mult * 2))
        for _ in range(sub):
            rk4_step(self.bodies, dt / sub)

        # Collision detection — must happen after integration, before visual update
        if self.collisions_on:
            did_merge, survivors = check_and_merge(self.bodies)
            if did_merge:
                self._rebuild_scene()
                self._build_ui()
                for idx in survivors:
                    self._merge_flash[idx] = 0.35

        # Visual update
        dt_real = self.clock.getDt()
        for i, (b, np_) in enumerate(zip(self.bodies, self.star_nodes)):
            np_.setPos(*b["pos"])
            base_rad = mass_to_radius(b["mass"])
            if i in self._merge_flash:
                t = self._merge_flash[i] - dt_real
                if t <= 0:
                    del self._merge_flash[i]
                    np_.setScale(base_rad)
                else:
                    self._merge_flash[i] = t
                    pulse = 1.0 + 1.5 * (t / 0.35)
                    np_.setScale(base_rad * pulse)
            else:
                np_.setScale(base_rad)

        self._update_trails()
        self._update_info_label()
        return task.cont

    # ------------------------------------------------------------------
    # Camera task (orbit + WASD fly)
    # ------------------------------------------------------------------

    def _compute_com(self):
        """Return centre-of-mass Vec3 (x/y/z) of all bodies."""
        total_m = sum(b["mass"] for b in self.bodies)
        return Vec3(
            sum(b["mass"] * b["pos"][0] for b in self.bodies) / total_m,
            sum(b["mass"] * b["pos"][1] for b in self.bodies) / total_m,
            sum(b["mass"] * b["pos"][2] for b in self.bodies) / total_m,
        )

    def _compute_td_target_height(self):
        """Compute the auto-zoom height needed to frame all bodies in top-down mode."""
        total_m = sum(b["mass"] for b in self.bodies)
        com = Vec3(
            sum(b["mass"] * b["pos"][0] for b in self.bodies) / total_m,
            sum(b["mass"] * b["pos"][1] for b in self.bodies) / total_m,
            0.0,
        )
        max_r = max(
            math.sqrt((b["pos"][0] - com.x)**2 + (b["pos"][1] - com.y)**2)
            + mass_to_radius(b["mass"])
            for b in self.bodies
        )
        padding = max(3.0, max_r * 0.25)
        half_vfov = math.radians(20.0)
        return (max_r + padding) / math.tan(half_vfov)

    def _compute_orbit_cam_pos(self):
        """Return the orbit camera world position given current cam_dist/heading/pitch."""
        pr = math.radians(self.cam_pitch)
        hr = math.radians(self.cam_heading)
        return self.cam_target + Vec3(
            self.cam_dist * math.cos(pr) * math.sin(hr),
           -self.cam_dist * math.cos(pr) * math.cos(hr),
            self.cam_dist * math.sin(pr),
        )

    def _camera_task(self, task):
        dt = self.clock.getDt()

        self._update_launch_indicator()

        # --- Smooth camera transition (orbit ↔ top-down) ---
        if self._cam_trans is not None:
            tr = self._cam_trans
            tr["t"] = min(tr["t"] + dt, tr["dur"])
            alpha = tr["t"] / tr["dur"]
            s = alpha * alpha * (3.0 - 2.0 * alpha)  # smoothstep

            if tr["to_td"]:
                # Entering top-down: target is overhead CoM position
                com = self._compute_com()
                auto_h = self._compute_td_target_height()
                height = max(5.0, min(TOP_DOWN_MAX_HEIGHT, auto_h - self.top_zoom_delta))
                to_pos = Vec3(com.x + self.top_pan_offset.x,
                              com.y + self.top_pan_offset.y,
                              height)
            else:
                # Leaving top-down: target is orbit position
                to_pos = self._compute_orbit_cam_pos()

            # Interpolate position
            cam_pos = tr["from_pos"] + (to_pos - tr["from_pos"]) * s

            # Interpolate HPR (shortest-path heading wrap)
            fh = tr["from_hpr"]
            th = tr["to_hpr"]
            dh = (th.x - fh.x + 180) % 360 - 180
            lerp_hpr = Vec3(
                fh.x + dh * s,
                fh.y + (th.y - fh.y) * s,
                fh.z + (th.z - fh.z) * s,
            )
            self.camera.setPos(cam_pos)
            self.camera.setHpr(lerp_hpr)

            # Keep LOD updated based on current interpolated height
            if tr["to_td"]:
                self._update_td_lod(cam_pos.z)
            else:
                self._update_orbit_lod()

            if tr["t"] >= tr["dur"]:
                self._cam_trans = None
                # Sync smooth height so there's no jump when TD takes over
                if self.top_down:
                    self._td_smooth_height = cam_pos.z + self.top_zoom_delta
            return task.cont

        if self.top_down:
            self._update_top_down_camera(dt)
        else:
            self._update_orbit_camera(dt)

        return task.cont

    def _update_orbit_camera(self, dt):
        if any(self._keys.values()):
            h = math.radians(self.cam_heading)
            fwd   = Vec3(-math.sin(h),  math.cos(h), 0)
            right = Vec3( math.cos(h),  math.sin(h), 0)
            speed = CAM_SPEED * (self.cam_dist / 10.0) * dt
            if self._keys["w"]: self.cam_target += fwd         * speed
            if self._keys["s"]: self.cam_target -= fwd         * speed
            if self._keys["d"]: self.cam_target += right       * speed
            if self._keys["a"]: self.cam_target -= right       * speed
            if self._keys["e"]: self.cam_target += Vec3(0,0,1) * speed
            if self._keys["q"]: self.cam_target -= Vec3(0,0,1) * speed

            # Arrow keys: orbit camera, smoothly pulling cam_target to CoM
            orbit_speed = 60.0 * dt  # degrees per second
            any_arrow = (self._keys["arrow_left"] or self._keys["arrow_right"] or
                         self._keys["arrow_up"]   or self._keys["arrow_down"])
            if any_arrow:
                # Exponential lerp toward CoM — slow drift (rate ~0.65/s)
                com = self._compute_com()
                t = min(1.0, 0.65 * dt)
                self.cam_target += (com - self.cam_target) * t

                if self._keys["arrow_left"]:  self.cam_heading -= orbit_speed
                if self._keys["arrow_right"]: self.cam_heading += orbit_speed
                if self._keys["arrow_up"]:    self.cam_pitch = min(89, self.cam_pitch + orbit_speed)
                if self._keys["arrow_down"]:  self.cam_pitch = max(-89, self.cam_pitch - orbit_speed)

            self._update_camera()

        if self._mouse_last is not None and self.mouseWatcherNode.hasMouse():
            mp = self.mouseWatcherNode.getMouse()
            mx, my = mp.getX(), mp.getY()
            dx = mx - self._mouse_last[0]
            dy = my - self._mouse_last[1]
            self._mouse_last = (mx, my)
            if self._mouse_btn == 1:
                self.cam_heading += dx * 120
                self.cam_pitch = max(-89, min(89, self.cam_pitch + dy * 80))
            elif self._mouse_btn == 3:
                h = math.radians(self.cam_heading)
                right = Vec3(math.cos(h), math.sin(h), 0)
                self.cam_target -= right         * dx * self.cam_dist * 0.5
                self.cam_target -= Vec3(0, 0, 1) * dy * self.cam_dist * 0.5
            self._update_camera()

    def _update_top_down_camera(self, dt):
        # Centre of mass — smoothed so sudden shifts (e.g. adding a body) lerp in
        total_m = sum(b["mass"] for b in self.bodies)
        raw_com = Vec3(
            sum(b["mass"] * b["pos"][0] for b in self.bodies) / total_m,
            sum(b["mass"] * b["pos"][1] for b in self.bodies) / total_m,
            0.0,
        )
        self._td_smooth_com += (raw_com - self._td_smooth_com) * min(1.0, 4.0 * dt)
        com = self._td_smooth_com

        # Bounding radius from CoM (use only x/y for top-down)
        max_r = max(
            math.sqrt((b["pos"][0] - com.x)**2 + (b["pos"][1] - com.y)**2) + mass_to_radius(b["mass"])
            for b in self.bodies
        )
        padding = max(3.0, max_r * 0.25)
        # h = (max_r + padding) / tan(half-vfov); Panda3D default vfov ~40°
        half_vfov = math.radians(20.0)
        auto_h = (max_r + padding) / math.tan(half_vfov)

        # Exponential smoothing so zoom-out when adding bodies is gradual
        smooth_rate = 3.5
        self._td_smooth_height += (auto_h - self._td_smooth_height) * min(1.0, smooth_rate * dt)
        height = max(5.0, min(TOP_DOWN_MAX_HEIGHT, self._td_smooth_height - self.top_zoom_delta))

        # Arrow keys: orbit around CoM (heading / elevation)
        # At elevation=90 (straight down) heading is degenerate — suppress left/right
        # to avoid invisible accumulation that causes a snap on first tilt.
        orbit_speed = 60.0 * dt
        if self.td_elevation < 89.5:
            if self._keys["arrow_left"]:  self.td_heading -= orbit_speed
            if self._keys["arrow_right"]: self.td_heading += orbit_speed
        if self._keys["arrow_up"]:    self.td_elevation = min(90.0, self.td_elevation + orbit_speed)
        if self._keys["arrow_down"]:  self.td_elevation = max(10.0, self.td_elevation - orbit_speed)

        # WASD pans the look-at offset (in world X/Y)
        if any(v for k, v in self._keys.items() if k not in ("arrow_left","arrow_right","arrow_up","arrow_down")):
            speed = CAM_SPEED * (height / 10.0) * dt
            if self._keys["w"]: self.top_pan_offset.y += speed
            if self._keys["s"]: self.top_pan_offset.y -= speed
            if self._keys["d"]: self.top_pan_offset.x += speed
            if self._keys["a"]: self.top_pan_offset.x -= speed

        # RMB drag also pans
        if self._mouse_last is not None and self.mouseWatcherNode.hasMouse():
            mp = self.mouseWatcherNode.getMouse()
            mx, my = mp.getX(), mp.getY()
            dx = mx - self._mouse_last[0]
            dy = my - self._mouse_last[1]
            self._mouse_last = (mx, my)
            if self._mouse_btn in (1, 3):
                pan_scale = height * 0.5
                self.top_pan_offset.x -= dx * pan_scale
                self.top_pan_offset.y -= dy * pan_scale

        # Compute camera position via spherical coords around look-at point
        el = math.radians(self.td_elevation)
        hr = math.radians(self.td_heading)
        look_at = com + self.top_pan_offset
        cam_offset = Vec3(
            height * math.cos(el) * math.sin(hr),
           -height * math.cos(el) * math.cos(hr),
            height * math.sin(el),
        )
        self.camera.setPos(look_at + cam_offset)
        self.camera.lookAt(look_at)
        self._update_td_lod(height)

    def _update_orbit_lod(self):
        for np_, max_dist in self._orbit_lod:
            np_.show() if self.cam_dist <= max_dist else np_.hide()

    def _update_td_lod(self, height):
        for np_, max_h in self._td_lod:
            np_.show() if height <= max_h else np_.hide()

    def _update_camera(self):
        pr = math.radians(self.cam_pitch)
        hr = math.radians(self.cam_heading)
        offset = Vec3(
            self.cam_dist * math.cos(pr) * math.sin(hr),
           -self.cam_dist * math.cos(pr) * math.cos(hr),
            self.cam_dist * math.sin(pr),
        )
        self.camera.setPos(self.cam_target + offset)
        self.camera.lookAt(self.cam_target)
        self._update_orbit_lod()

    def _mouse_dn(self, btn):
        if not self.mouseWatcherNode.hasMouse():
            return
        mp = self.mouseWatcherNode.getMouse()
        self._mouse_btn = btn
        # LMB: try to grab a body for launch; fall back to orbit drag
        if btn == 1 and self._try_launch_grab(mp.getX(), mp.getY()):
            return
        self._mouse_last = (mp.getX(), mp.getY())

    def _mouse_up(self):
        if self._launch_idx is not None:
            self._apply_launch()
            self._cancel_launch()
        self._mouse_last = None
        self._mouse_btn  = None

    # ------------------------------------------------------------------
    # Click-and-launch
    # ------------------------------------------------------------------

    def _try_launch_grab(self, mx, my):
        """Return True and grab a body if the click is near one."""
        best_idx  = None
        best_dist = 0.12  # max click radius in NDC units
        lens = self.cam.node().getLens()
        for i, b in enumerate(self.bodies):
            cam_pt = self.camera.getRelativePoint(self.render, LPoint3f(*b["pos"]))
            p2d = LPoint2f()
            if lens.project(cam_pt, p2d):
                d = math.hypot(p2d.x - mx, p2d.y - my)
                if d < best_dist:
                    best_dist = d
                    best_idx  = i
        if best_idx is not None:
            self._launch_idx        = best_idx
            self._launch_mx0        = mx
            self._launch_my0        = my
            self._launch_impulse    = Vec3(0, 0, 0)
            self._launch_was_paused = self.paused
            self.paused             = True   # freeze sim while aiming
            return True
        return False

    def _update_launch_indicator(self):
        """Compute drag-based impulse and redraw the launch arrow each frame."""
        if self._launch_idx is None:
            return
        if self._launch_idx >= len(self.bodies):
            self._cancel_launch()
            return

        if self._launch_indicator:
            self._launch_indicator.removeNode()
            self._launch_indicator = None

        if not self.mouseWatcherNode.hasMouse():
            return

        mp = self.mouseWatcherNode.getMouse()
        ddx = mp.getX() - self._launch_mx0
        ddy = mp.getY() - self._launch_my0
        drag_dist = math.hypot(ddx, ddy)

        if drag_dist < 1e-4:
            self._launch_impulse = Vec3(0, 0, 0)
            return

        # Project drag onto the camera's screen plane (right + up axes in world)
        cam_right = self.render.getRelativeVector(self.camera, Vec3(1, 0, 0))
        cam_up    = self.render.getRelativeVector(self.camera, Vec3(0, 0, 1))
        drag_world = cam_right * ddx + cam_up * ddy

        # Launch direction is OPPOSITE to drag (slingshot)
        launch_dir = -drag_world
        launch_dir.normalize()
        speed = min(drag_dist * LAUNCH_DRAG_SCALE, LAUNCH_MAX_SPEED)
        self._launch_impulse = launch_dir * speed

        frac   = speed / LAUNCH_MAX_SPEED
        origin = Vec3(*self.bodies[self._launch_idx]["pos"])
        tip    = origin + launch_dir * speed

        # Color: green → yellow → red as speed increases
        cr = min(1.0, frac * 2)
        cg = min(1.0, (1.0 - frac) * 2)

        ls = LineSegs()
        ls.setThickness(3.0)
        ls.setColor(cr, cg, 0.1, 1.0)
        ls.moveTo(origin)
        ls.drawTo(tip)

        # Arrowhead
        right = launch_dir.cross(Vec3(0, 0, 1))
        if right.length() < 0.01:
            right = Vec3(1, 0, 0)
        right.normalize()
        up_t = launch_dir.cross(right)
        head = max(0.06, speed * 0.12)
        for tan in (right, -right, up_t, -up_t):
            ls.moveTo(tip)
            ls.drawTo(tip - launch_dir * head + tan * head * 0.5)

        np_ = self.render.attachNewNode(ls.create())
        np_.setLightOff()
        self._launch_indicator = np_

    def _apply_launch(self):
        if self._launch_idx is None or self._launch_idx >= len(self.bodies):
            return
        imp = self._launch_impulse
        b = self.bodies[self._launch_idx]
        b["vel"][0] += imp.x
        b["vel"][1] += imp.y
        b["vel"][2] += imp.z

    def _cancel_launch(self):
        self.paused      = self._launch_was_paused  # restore previous pause state
        self._launch_idx = None
        if self._launch_indicator:
            self._launch_indicator.removeNode()
            self._launch_indicator = None

    def _zoom(self, delta):
        if self.top_down:
            # Positive delta = scroll up = zoom in = reduce auto height
            self.top_zoom_delta = max(-100.0, min(TOP_DOWN_MAX_HEIGHT - 5.0, self.top_zoom_delta + delta * 4))
        else:
            self.cam_dist = max(2.0, min(200.0, self.cam_dist - delta))
            self._update_camera()

    def _toggle_top_down(self):
        # Capture camera state before switching so we can transition smoothly
        from_pos = Vec3(self.camera.getPos())
        from_hpr = Vec3(self.camera.getHpr())

        self.top_down = not self.top_down
        if self.top_down:
            self.top_pan_offset = Vec3(0, 0, 0)
            self.top_zoom_delta = 0.0
            self.td_heading   = self.cam_heading  # start from orbit heading so tilt is oriented
            self.td_elevation = 90.0
            # Snap smooth CoM to actual CoM so there's no initial lerp from wrong position
            raw = self._compute_com()
            self._td_smooth_com = Vec3(raw.x, raw.y, 0.0)
            # Initialise smooth height from current camera Z so first frame doesn't jump
            self._td_smooth_height = max(5.0, from_pos.z)
            # Target orientation: looking straight down
            to_hpr = Vec3(0, -90, 0)
            # Switch starfields immediately (camera animates smoothly)
            for np_, _ in self._orbit_lod:
                np_.hide()
        else:
            # Target orientation: whatever the orbit camera would produce via lookAt
            # H = cam_heading, P = -cam_pitch (camera looks down when above target)
            to_hpr = Vec3(self.cam_heading, -self.cam_pitch, 0)
            for np_, _ in self._td_lod:
                np_.hide()

        # Start smooth transition
        self._cam_trans = {
            "from_pos": from_pos,
            "from_hpr": from_hpr,
            "to_hpr":   to_hpr,
            "t":   0.0,
            "dur": 0.5,
            "to_td": self.top_down,
        }
        self._build_ui()

    def _set_key(self, key, val):
        self._keys[key] = val

    # ------------------------------------------------------------------
    # UI (fully dynamic — rebuilt whenever body count changes)
    # ------------------------------------------------------------------

    def _build_ui(self):
        if hasattr(self, "_ui_root") and self._ui_root:
            self._ui_root.destroy()

        n = len(self.bodies)
        row_h    = 0.115
        hdr_h    = 0.22
        footer_h = 0.62
        panel_h  = hdr_h + n * row_h + footer_h

        self._ui_root = DirectFrame(
            frameColor=(0.05, 0.05, 0.12, 0.84),
            frameSize=(-0.01, 0.64, -panel_h, 0.0),
            pos=(-1.28, 0, min(0.88, panel_h * 0.5 + 0.05)),
            parent=self.aspect2d,
        )

        # Title
        DirectLabel(
            text="N-Body Simulator",
            text_scale=0.052,
            text_fg=(1, 1, 1, 1),
            frameColor=(0, 0, 0, 0),
            pos=(0.30, 0, -0.06),
            parent=self._ui_root,
        )

        # Info line
        self._info_label = DirectLabel(
            text="",
            text_scale=0.036,
            text_fg=(0.8, 0.9, 1.0, 1),
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(0.02, 0, -0.14),
            parent=self._ui_root,
        )

        # Body rows
        self._mass_sliders = []
        self._mass_labels  = []

        for i, b in enumerate(self.bodies):
            cr, cg, cb = b["color"]
            y = -hdr_h - i * row_h

            DirectLabel(
                text=f"#{i+1}",
                text_scale=0.040,
                text_fg=(cr, cg, cb, 1),
                frameColor=(0, 0, 0, 0),
                pos=(0.04, 0, y),
                parent=self._ui_root,
            )

            lbl = DirectLabel(
                text=f"{b['mass']:.2f}",
                text_scale=0.036,
                text_fg=(0.9, 0.9, 0.9, 1),
                frameColor=(0, 0, 0, 0),
                pos=(0.58, 0, y),
                parent=self._ui_root,
            )
            self._mass_labels.append(lbl)

            sl = DirectSlider(
                range=(0.1, 5.0),
                value=b["mass"],
                pageSize=0.1,
                scale=0.24,
                pos=(0.30, 0, y - 0.045),
                thumb_frameColor=(cr, cg, cb, 1),
                frameColor=(0.18, 0.18, 0.28, 1),
                parent=self._ui_root,
                command=self._mass_changed,
                extraArgs=[i],
            )
            self._mass_sliders.append(sl)

            # Remove button (only if >1 body)
            if len(self.bodies) > 1:
                DirectButton(
                    text="x",
                    text_scale=0.032,
                    frameSize=(-0.025, 0.025, -0.022, 0.028),
                    frameColor=(0.5, 0.15, 0.15, 1),
                    text_fg=(1, 0.6, 0.6, 1),
                    pos=(0.615, 0, y - 0.010),
                    parent=self._ui_root,
                    command=self._remove_body,
                    extraArgs=[i],
                    relief=1,
                )

        # --- footer ---
        fy = -hdr_h - n * row_h - 0.04

        # Preset buttons
        for pi, name in enumerate(PRESET_NAMES):
            DirectButton(
                text=name,
                text_scale=0.036,
                frameSize=(-0.095, 0.095, -0.028, 0.036),
                frameColor=(0.2, 0.3, 0.5, 1),
                text_fg=(1, 1, 1, 1),
                pos=(0.10 + pi * 0.19, 0, fy),
                parent=self._ui_root,
                command=self._load_preset,
                extraArgs=[pi],
                relief=1,
            )

        # Add body button
        add_color = (0.2, 0.5, 0.2, 1) if n < MAX_BODIES else (0.3, 0.3, 0.3, 1)
        DirectButton(
            text=f"+ Add Body ({n}/{MAX_BODIES})",
            text_scale=0.034,
            frameSize=(-0.17, 0.17, -0.028, 0.036),
            frameColor=add_color,
            text_fg=(0.8, 1.0, 0.8, 1),
            pos=(0.32, 0, fy - 0.09),
            parent=self._ui_root,
            command=self._add_body,
            relief=1,
        )

        # Collisions toggle
        coll_color = (0.2, 0.45, 0.45, 1) if self.collisions_on else (0.35, 0.2, 0.2, 1)
        coll_label = "Collisions: ON [C]" if self.collisions_on else "Collisions: OFF [C]"
        DirectButton(
            text=coll_label,
            text_scale=0.034,
            frameSize=(-0.17, 0.17, -0.028, 0.036),
            frameColor=coll_color,
            text_fg=(0.8, 1.0, 1.0, 1),
            pos=(0.32, 0, fy - 0.19),
            parent=self._ui_root,
            command=self._toggle_collisions,
            relief=1,
        )

        # Top-down overview toggle
        td_color = (0.35, 0.25, 0.55, 1) if self.top_down else (0.2, 0.2, 0.35, 1)
        td_label = "Overview: ON [T]" if self.top_down else "Overview: OFF [T]"
        DirectButton(
            text=td_label,
            text_scale=0.034,
            frameSize=(-0.17, 0.17, -0.028, 0.036),
            frameColor=td_color,
            text_fg=(0.85, 0.75, 1.0, 1),
            pos=(0.32, 0, fy - 0.29),
            parent=self._ui_root,
            command=self._toggle_top_down,
            relief=1,
        )

        # Pause / Reset
        DirectButton(
            text="Pause [Space]",
            text_scale=0.033,
            frameSize=(-0.13, 0.13, -0.026, 0.033),
            frameColor=(0.35, 0.18, 0.18, 1),
            text_fg=(1, 1, 1, 1),
            pos=(0.17, 0, fy - 0.40),
            parent=self._ui_root,
            command=self._toggle_pause,
        )
        DirectButton(
            text="Reset [R]",
            text_scale=0.033,
            frameSize=(-0.11, 0.11, -0.026, 0.033),
            frameColor=(0.18, 0.32, 0.18, 1),
            text_fg=(1, 1, 1, 1),
            pos=(0.50, 0, fy - 0.40),
            parent=self._ui_root,
            command=self._reset,
        )

        # Help
        DirectLabel(
            text=(
                "WASD/QE: fly   LMB: orbit   RMB: pan   Wheel: zoom\n"
                "[1/2/3] preset   [Space] pause   [R] reset   [+/-] speed\n"
                "[F1] trails   [F2] UI   [F] fullscreen   [C] collisions   [T] overview"
            ),
            text_scale=0.028,
            text_fg=(0.55, 0.55, 0.65, 1),
            text_align=TextNode.ALeft,
            frameColor=(0, 0, 0, 0),
            pos=(0.02, 0, fy - 0.51),
            parent=self._ui_root,
        )

        if not self.show_ui:
            self._ui_root.hide()
        self._ui_built = True

    def _mass_changed(self, body_idx):
        if body_idx >= len(self._mass_sliders):
            return
        val = self._mass_sliders[body_idx]["value"]
        self.bodies[body_idx]["mass"] = val
        self._mass_labels[body_idx]["text"] = f"{val:.2f}"
        self.star_nodes[body_idx].setScale(mass_to_radius(val))

    def _update_info_label(self):
        ke = sum(
            0.5 * b["mass"] * sum(v*v for v in b["vel"])
            for b in self.bodies
        )
        status = "PAUSED" if self.paused else f"x{self.speed_mult:.1f}"
        self._info_label["text"] = (
            f"{len(self.bodies)} bodies   {PRESET_NAMES[self.preset_idx]}   {status}\n"
            f"KE: {ke:.3f}"
        )

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _toggle_pause(self):
        self.paused = not self.paused

    def _change_speed(self, delta):
        self.speed_mult = max(0.1, min(10.0, self.speed_mult + delta))

    def _toggle_trails(self):
        self.show_trails = not self.show_trails
        if not self.show_trails:
            for np_ in self.trail_nodes:
                np_.node().removeAllChildren()

    def _toggle_fullscreen(self):
        from panda3d.core import WindowProperties
        props = WindowProperties()
        props.setFullscreen(not self.win.getProperties().getFullscreen())
        self.win.requestProperties(props)

    def _toggle_collisions(self):
        self.collisions_on = not self.collisions_on
        self._build_ui()

    def _toggle_ui(self):
        self.show_ui = not self.show_ui
        if self.show_ui:
            self._ui_root.show()
        else:
            self._ui_root.hide()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = NBodySim()
    app.run()
