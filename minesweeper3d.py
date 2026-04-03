#!/usr/bin/env python3
"""3D Minesweeper — Panda3D"""

from __future__ import annotations
import json
import math
import os
import random
import time
from collections import deque

from direct.showbase.ShowBase import ShowBase
from direct.gui.DirectGui import DirectFrame, DirectButton, DirectLabel
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import (
    AmbientLight, DirectionalLight,
    BitMask32, Point3, Vec4,
    CollisionBox, CollisionNode, CollisionRay,
    CollisionHandlerQueue, CollisionTraverser,
    Geom, GeomNode, GeomTriangles,
    GeomVertexData, GeomVertexFormat, GeomVertexWriter,
    NodePath, TextNode, WindowProperties,
)

# ──────────────────────────────────────────────────────────────────────────────
# Pure game logic
# ──────────────────────────────────────────────────────────────────────────────

def make_mines(rows, cols, count, safe_r, safe_c):
    safe = {(r, c)
            for r in range(max(0, safe_r - 1), min(rows, safe_r + 2))
            for c in range(max(0, safe_c - 1), min(cols, safe_c + 2))}
    pool = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in safe]
    return set(random.sample(pool, min(count, len(pool))))


def neighbours(rows, cols, r, c):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                yield nr, nc


def adj_count(mines, rows, cols, r, c):
    return sum(1 for nr, nc in neighbours(rows, cols, r, c) if (nr, nc) in mines)


def flood_reveal(revealed, mines, rows, cols, r, c):
    q = deque([(r, c)])
    while q:
        rr, cc = q.popleft()
        if (rr, cc) in revealed:
            continue
        revealed.add((rr, cc))
        if adj_count(mines, rows, cols, rr, cc) == 0:
            for nr, nc in neighbours(rows, cols, rr, cc):
                if (nr, nc) not in revealed:
                    q.append((nr, nc))


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────

def _box_geom(sx, sy, sz):
    fmt  = GeomVertexFormat.getV3n3()
    vd   = GeomVertexData('box', fmt, Geom.UHStatic)
    vw   = GeomVertexWriter(vd, 'vertex')
    nw   = GeomVertexWriter(vd, 'normal')
    tris = GeomTriangles(Geom.UHStatic)
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    idx = [0]

    def quad(pts, nm):
        base = idx[0]
        for p in pts:
            vw.addData3(*p)
            nw.addData3(*nm)
        tris.addVertices(base, base + 1, base + 2)
        tris.addVertices(base, base + 2, base + 3)
        idx[0] += 4

    quad([(-hx,-hy, hz),( hx,-hy, hz),( hx, hy, hz),(-hx, hy, hz)], ( 0, 0, 1))
    quad([(-hx,-hy,-hz),(-hx, hy,-hz),( hx, hy,-hz),( hx,-hy,-hz)], ( 0, 0,-1))
    quad([(-hx, hy,-hz),(-hx, hy, hz),( hx, hy, hz),( hx, hy,-hz)], ( 0, 1, 0))
    quad([(-hx,-hy,-hz),( hx,-hy,-hz),( hx,-hy, hz),(-hx,-hy, hz)], ( 0,-1, 0))
    quad([( hx,-hy,-hz),( hx, hy,-hz),( hx, hy, hz),( hx,-hy, hz)], ( 1, 0, 0))
    quad([(-hx,-hy,-hz),(-hx,-hy, hz),(-hx, hy, hz),(-hx, hy,-hz)], (-1, 0, 0))

    geom = Geom(vd)
    geom.addPrimitive(tris)
    return geom


def make_box_np(name, sx=1.0, sy=1.0, sz=0.25):
    node = GeomNode(name)
    node.addGeom(_box_geom(sx, sy, sz))
    return NodePath(node)


def make_sphere_np(name, radius=0.28, stacks=10, slices=12):
    import math
    fmt  = GeomVertexFormat.getV3n3()
    vd   = GeomVertexData(name, fmt, Geom.UHStatic)
    vw   = GeomVertexWriter(vd, 'vertex')
    nw   = GeomVertexWriter(vd, 'normal')
    tris = GeomTriangles(Geom.UHStatic)

    for i in range(stacks + 1):
        lat = math.pi * (-0.5 + i / stacks)
        for j in range(slices + 1):
            lon = 2 * math.pi * j / slices
            x = math.cos(lat) * math.cos(lon)
            y = math.cos(lat) * math.sin(lon)
            z = math.sin(lat)
            vw.addData3(x * radius, y * radius, z * radius)
            nw.addData3(x, y, z)

    for i in range(stacks):
        for j in range(slices):
            a = i * (slices + 1) + j
            tris.addVertices(a, a + slices + 1, a + 1)
            tris.addVertices(a + slices + 1, a + slices + 2, a + 1)

    geom = Geom(vd)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return NodePath(node)


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

SPACING    = 1.1
TILE_W     = 0.95
TILE_H     = 0.22
HIDDEN_Z   =  0.00
REVEALED_Z = -0.12

NUM_COLORS = {
    1: (0.15, 0.35, 1.00, 1),
    2: (0.05, 0.65, 0.15, 1),
    3: (0.95, 0.15, 0.15, 1),
    4: (0.45, 0.00, 0.75, 1),
    5: (0.75, 0.10, 0.10, 1),
    6: (0.00, 0.75, 0.75, 1),
    7: (0.10, 0.10, 0.10, 1),
    8: (0.50, 0.50, 0.50, 1),
}

LEVELS = [
    ('Easy   9×9  / 10 mines',   9,  9, 10),
    ('Medium 16×16 / 40 mines', 16, 16, 40),
    ('Hard   16×30 / 99 mines', 16, 30, 99),
]

# Map (rows, cols, mines) -> human name used as the JSON key
LEVEL_KEYS = {(9, 9, 10): 'Easy', (16, 16, 40): 'Medium', (16, 30, 99): 'Hard'}

_SCORES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'highscores.json')


# ──────────────────────────────────────────────────────────────────────────────
# High score manager
# ──────────────────────────────────────────────────────────────────────────────

class HighScoreManager:
    def __init__(self):
        self._scores: dict = {}
        self._load()

    def _load(self):
        try:
            with open(_SCORES_PATH) as f:
                self._scores = json.load(f)
        except Exception:
            self._scores = {}

    def _save(self):
        try:
            with open(_SCORES_PATH, 'w') as f:
                json.dump(self._scores, f, indent=2)
        except Exception:
            pass

    def best(self, key: str | None) -> float | None:
        if key is None:
            return None
        return self._scores.get(key)

    def update(self, key: str | None, elapsed: float) -> bool:
        """Record elapsed (seconds). Returns True if it's a new personal best."""
        if key is None:
            return False
        prev = self._scores.get(key)
        if prev is None or elapsed < prev:
            self._scores[key] = round(elapsed, 2)
            self._save()
            return True
        return False

    @staticmethod
    def fmt(secs: float | None) -> str:
        if secs is None:
            return '--:--'
        m, s = divmod(int(secs), 60)
        return f'{m}:{s:02d}'


# ──────────────────────────────────────────────────────────────────────────────
# Application
# ──────────────────────────────────────────────────────────────────────────────

class Minesweeper3D(ShowBase):

    def __init__(self):
        super().__init__()
        self.setBackgroundColor(0.10, 0.10, 0.15, 1)
        self.disableMouse()

        # Game state
        self.rows = self.cols = self.mine_count = 0
        self.mines:    set = set()
        self.revealed: set = set()
        self.flagged:  set = set()
        self.started = self.game_over = self.won = False

        # Scene nodes
        self.board: NodePath | None = None
        self.tiles: dict  = {}   # (r,c) -> tile NodePath
        self.deco:  dict  = {}   # (r,c) -> decoration NodePath
        self.cnodes: dict = {}   # (r,c) -> collision NodePath (removed on reveal)
        self._adj:  dict  = {}   # (r,c) -> precomputed adjacent mine count

        # Camera — actual values (what's rendered)
        self._cam_h    = 200.0
        self._cam_p    = -48.0
        self._cam_dist = 18.0
        self._cam_fx   = 0.0
        self._cam_fy   = 0.0
        # Camera — target values (inputs write here; actuals lerp toward these)
        self._t_cam_h    = 200.0
        self._t_cam_p    = -48.0
        self._t_cam_dist = 18.0
        # View mode
        self._2d_mode  = False
        self._saved_3d: tuple | None = None   # (h, p, dist) saved when entering 2D
        # WASD pan velocity (decays each frame)
        self._vel_x    = 0.0
        self._vel_y    = 0.0
        self._drag_on  = False
        self._drag0    = (0.0, 0.0)
        self._drag_h0  = 0.0
        self._drag_p0  = 0.0
        self._alt_held = False
        self._wasd     = {k: False for k in 'wasd'}

        # High scores & timer
        self._hs          = HighScoreManager()
        self._start_time: float | None = None
        self._elapsed     = 0.0

        # UI
        self._menu_frame: DirectFrame | None = None
        self._overlay:    DirectFrame | None = None
        self._hud:        DirectFrame | None = None
        self._mines_ost:  OnscreenText | None = None
        self._timer_ost:  OnscreenText | None = None

        self._setup_lights()
        self._setup_picker()
        self._setup_input()
        self._show_menu()

    # ── Lighting ──────────────────────────────────────────────────────────────

    def _setup_lights(self):
        al = AmbientLight('amb')
        al.setColor((0.30, 0.30, 0.34, 1))
        self.render.setLight(self.render.attachNewNode(al))

        sun = DirectionalLight('sun')
        sun.setColor((1.00, 0.95, 0.82, 1))
        snp = self.render.attachNewNode(sun)
        snp.setHpr(50, -55, 0)
        self.render.setLight(snp)

        fill = DirectionalLight('fill')
        fill.setColor((0.18, 0.20, 0.28, 1))
        fnp = self.render.attachNewNode(fill)
        fnp.setHpr(230, -20, 0)
        self.render.setLight(fnp)

    # ── Mouse picking ─────────────────────────────────────────────────────────

    def _setup_picker(self):
        self._picker     = CollisionTraverser('picker')
        self._pick_queue = CollisionHandlerQueue()
        pnode = CollisionNode('mouse_ray')
        pnode.setFromCollideMask(BitMask32.bit(1))
        pnode.setIntoCollideMask(BitMask32.allOff())
        self._pick_ray = CollisionRay()
        pnode.addSolid(self._pick_ray)
        self._picker_np = self.camera.attachNewNode(pnode)
        self._picker.addCollider(self._picker_np, self._pick_queue)

    def _pick(self):
        """Return (row, col) of the tile under the mouse cursor, or None."""
        if not self.mouseWatcherNode.hasMouse() or not self.board:
            return None
        mpos = self.mouseWatcherNode.getMouse()
        self._pick_ray.setFromLens(self.camNode, mpos.x, mpos.y)
        self._picker.traverse(self.board)
        if self._pick_queue.getNumEntries() == 0:
            return None
        self._pick_queue.sortEntries()
        name = self._pick_queue.getEntry(0).getIntoNode().getName()
        try:
            _, r, c = name.split('_')
            return int(r), int(c)
        except Exception:
            return None

    # ── Input ─────────────────────────────────────────────────────────────────

    def _setup_input(self):
        self.accept('mouse1',        self._on_left_click)
        self.accept('mouse1-up',     self._lmb_up)
        self.accept('mouse3',        self._on_right_click)
        self.accept('mouse2',        self._drag_begin)
        self.accept('mouse2-up',     self._drag_end)
        self.accept('wheel_up',      self._zoom, [+1])
        self.accept('wheel_down',    self._zoom, [-1])
        self.accept('alt',           self._alt_down)
        self.accept('alt-up',        self._alt_up)
        for ev, args in [('arrow_left',[-6,0]),('arrow_right',[+6,0]),
                         ('arrow_up',[0,+6]),('arrow_down',[0,-6])]:
            self.accept(ev,          self._key_orbit, args)
            self.accept(ev+'-repeat',self._key_orbit, args)
        self.accept('f',             self._toggle_fullscreen)
        self.accept('tab',           self._toggle_2d_mode)
        for k in 'wasd':
            self.accept(k,      self._wasd.__setitem__, [k, True])
            self.accept(k+'-up',self._wasd.__setitem__, [k, False])
        self.accept('r',             self._restart)
        self.accept('escape',        self._show_menu)
        self.taskMgr.add(self._drag_task, 'cam_drag')

    # ── Camera orbit ──────────────────────────────────────────────────────────

    def _place_camera(self):
        h  = math.radians(self._cam_h)
        p  = math.radians(self._cam_p)
        d  = self._cam_dist
        ox =  d * math.cos(p) * math.sin(h)
        oy =  d * math.cos(p) * math.cos(h)
        oz =  d * math.sin(-p)
        self.camera.setPos(self._cam_fx + ox, self._cam_fy - oy, oz)
        if self._cam_p < -88.0:
            # Straight-down: lookAt is degenerate, set orientation explicitly
            self.camera.setHpr(0, -90, 0)
        else:
            self.camera.lookAt(self._cam_fx, self._cam_fy, 0)

    def _zoom(self, direction):
        self._t_cam_dist = max(6, min(150, self._t_cam_dist - direction * 2.5))

    def _clamp_pan(self):
        """Keep the focus point within the board boundary."""
        if not self.board or not self.cols or not self.rows:
            return
        max_x = (self.cols - 1) * SPACING
        max_y = (self.rows - 1) * SPACING
        new_fx = max(0.0, min(max_x, self._cam_fx))
        new_fy = max(0.0, min(max_y, self._cam_fy))
        # Kill velocity on clamped axes so it doesn't accumulate against the wall
        if new_fx != self._cam_fx:
            self._vel_x = 0.0
        if new_fy != self._cam_fy:
            self._vel_y = 0.0
        self._cam_fx = new_fx
        self._cam_fy = new_fy

    def _drag_begin(self):
        if self._2d_mode:
            return
        if self.mouseWatcherNode.hasMouse():
            m = self.mouseWatcherNode.getMouse()
            self._drag_on  = True
            self._drag0    = (m.x, m.y)
            self._drag_h0  = self._cam_h
            self._drag_p0  = self._cam_p

    def _drag_end(self):
        self._drag_on = False

    def _lmb_up(self):
        # Stop an Alt+LMB orbit drag when the button is released
        if self._drag_on:
            self._drag_end()

    def _alt_down(self):
        self._alt_held = True

    def _alt_up(self):
        self._alt_held = False

    def _key_orbit(self, dh, dp):
        if self._2d_mode:
            return
        self._t_cam_h += dh
        self._t_cam_p  = max(-85, min(-10, self._t_cam_p + dp))

    def _toggle_fullscreen(self):
        props = WindowProperties()
        props.setFullscreen(not self.win.getProperties().getFullscreen())
        self.win.requestProperties(props)

    def _toggle_fullscreen_menu(self, frm):
        self._toggle_fullscreen()
        # Rebuild menu so button label reflects new state
        frm.destroy()
        self._menu_frame = None
        self._show_menu()

    def _toggle_2d_mode(self):
        if not self.board:
            return
        self._2d_mode = not self._2d_mode
        if self._2d_mode:
            self._saved_3d = (self._t_cam_h, self._t_cam_p, self._t_cam_dist)
            # Snap heading to 0 so WASD aligns with the top-down screen orientation
            # (safe because lookAt handles orientation during the pitch transition)
            self._cam_h = self._t_cam_h = 0.0
            # Center focus on board
            self._cam_fx = (self.cols - 1) * SPACING / 2
            self._cam_fy = (self.rows - 1) * SPACING / 2
            # Compute distance to fit whole board using the actual lens FOV
            fov = self.camLens.getFov()
            board_hw = (self.cols - 1) * SPACING / 2
            board_hh = (self.rows - 1) * SPACING / 2
            d_h = board_hw / math.tan(math.radians(fov[0] / 2))
            d_v = board_hh / math.tan(math.radians(fov[1] / 2))
            self._t_cam_dist = max(d_h, d_v) * 1.15
            self._t_cam_p = -90.0
        else:
            if self._saved_3d:
                self._t_cam_h, self._t_cam_p, self._t_cam_dist = self._saved_3d

    def _drag_task(self, task):
        dirty = False

        # ── Alt+LMB / MMB orbit drag (direct, follows mouse exactly) ──────────
        if self._drag_on and self.mouseWatcherNode.hasMouse():
            m  = self.mouseWatcherNode.getMouse()
            dx = m.x - self._drag0[0]
            dy = m.y - self._drag0[1]
            new_h = self._drag_h0 - dx * 90
            new_p = max(-85, min(-10, self._drag_p0 + dy * 70))
            self._cam_h = self._t_cam_h = new_h
            self._cam_p = self._t_cam_p = new_p
            dirty = True

        # ── Smooth zoom (slow lerp for large jumps, e.g. entering 2D) ───────────
        dz = self._t_cam_dist - self._cam_dist
        if abs(dz) > 0.001:
            self._cam_dist += dz * (0.05 if abs(dz) > 5 else 0.15)
            dirty = True

        # ── Smooth orbit (slow pitch lerp for large swings like 3D↔2D) ─────────
        dh = self._t_cam_h - self._cam_h
        dp = self._t_cam_p - self._cam_p
        if abs(dh) > 0.01 or abs(dp) > 0.01:
            self._cam_h += dh * 0.15
            self._cam_p += dp * (0.05 if abs(dp) > 5 else 0.15)
            dirty = True

        # ── Live timer ────────────────────────────────────────────────────────
        if self.started and not self.game_over and not self.won and self._start_time:
            self._elapsed = time.time() - self._start_time
            if self._timer_ost:
                self._timer_ost.setText(HighScoreManager.fmt(self._elapsed))

        # ── Smooth WASD pan (velocity + friction) ─────────────────────────────
        if self.board and any(self._wasd.values()):
            accel = self._cam_dist * 0.00225   # 1/4 of original 0.009
            h = math.radians(self._cam_h)
            fwd_x, fwd_y = -math.sin(h),  math.cos(h)
            rgt_x, rgt_y =  math.cos(h),  math.sin(h)
            if self._wasd['w']:
                self._vel_x += fwd_x * accel
                self._vel_y += fwd_y * accel
            if self._wasd['s']:
                self._vel_x -= fwd_x * accel
                self._vel_y -= fwd_y * accel
            if self._wasd['d']:
                self._vel_x += rgt_x * accel
                self._vel_y += rgt_y * accel
            if self._wasd['a']:
                self._vel_x -= rgt_x * accel
                self._vel_y -= rgt_y * accel

        if abs(self._vel_x) > 0.0001 or abs(self._vel_y) > 0.0001:
            self._cam_fx += self._vel_x
            self._cam_fy += self._vel_y
            self._clamp_pan()
            self._vel_x  *= 0.78   # friction
            self._vel_y  *= 0.78
            dirty = True

        if dirty and self.board:
            self._place_camera()

        return task.cont

    # ── Menu ──────────────────────────────────────────────────────────────────

    def _show_menu(self):
        self._teardown_game()
        if self._menu_frame:
            self._menu_frame.destroy()

        frm = DirectFrame(
            frameColor=(0.08, 0.08, 0.13, 0.95),
            frameSize=(-0.62, 0.62, -0.78, 0.68),
        )
        DirectLabel(
            parent=frm, text='MINESWEEPER 3D',
            scale=0.11, pos=(0, 0, 0.46),
            text_fg=(0.95, 0.85, 0.10, 1),
            frameColor=(0, 0, 0, 0),
        )
        DirectLabel(
            parent=frm,
            text='LMB=Reveal  RMB=Flag  Scroll=Zoom  WASD=Pan  Arrows/Alt+LMB=Orbit',
            scale=0.048, pos=(0, 0, 0.30),
            text_fg=(0.65, 0.65, 0.70, 1),
            frameColor=(0, 0, 0, 0),
        )
        for i, (label, rows, cols, mines) in enumerate(LEVELS):
            def _start(r=rows, c=cols, m=mines):
                frm.destroy()
                self._menu_frame = None
                self._start_game(r, c, m)
            btn_y = 0.08 - i * 0.26
            DirectButton(
                parent=frm, text=label,
                scale=0.075, pos=(0, 0, btn_y),
                command=_start,
                frameColor=(0.20, 0.27, 0.38, 1),
                text_fg=(1, 1, 1, 1),
                relief=1, pad=(0.35, 0.18),
            )
            key  = LEVEL_KEYS.get((rows, cols, mines))
            best = self._hs.best(key)
            DirectLabel(
                parent=frm,
                text=f'Best: {HighScoreManager.fmt(best)}',
                scale=0.052, pos=(0, 0, btn_y - 0.10),
                text_fg=(0.60, 0.75, 0.60, 1) if best else (0.45, 0.45, 0.48, 1),
                frameColor=(0, 0, 0, 0),
            )
        is_fs = self.win.getProperties().getFullscreen()
        DirectButton(
            parent=frm,
            text=('[ ] Windowed', '[x] Fullscreen', '[x] Fullscreen', '[ ] Windowed')[0 if not is_fs else 1],
            scale=0.052, pos=(0, 0, -0.68),
            command=self._toggle_fullscreen_menu,
            extraArgs=[frm],
            frameColor=(0.15, 0.18, 0.25, 1),
            text_fg=(0.80, 0.85, 1.0, 1),
            relief=1, pad=(0.25, 0.12),
        )
        self._menu_frame = frm

    # ── Game lifecycle ────────────────────────────────────────────────────────

    def _start_game(self, rows, cols, mine_count):
        self._teardown_game()
        self.rows, self.cols, self.mine_count = rows, cols, mine_count
        self.mines    = set()
        self.revealed = set()
        self.flagged  = set()
        self.started = self.game_over = self.won = False

        self._cam_fx = (cols - 1) * SPACING / 2
        self._cam_fy = (rows - 1) * SPACING / 2
        self._t_cam_h    = self._cam_h
        self._t_cam_p    = self._cam_p
        self._t_cam_dist = self._cam_dist
        self._vel_x = self._vel_y = 0.0
        self._start_time = None
        self._elapsed    = 0.0
        self._2d_mode  = False
        self._saved_3d = None
        self._adj   = {}
        self.cnodes = {}

        self.board = self.render.attachNewNode('board')
        self._build_tiles()
        self._build_hud()
        self._place_camera()

    def _restart(self):
        if self.rows:
            self._start_game(self.rows, self.cols, self.mine_count)

    def _teardown_game(self):
        if self.board:
            self.board.removeNode()
            self.board = None
        self.tiles  = {}
        self.deco   = {}
        self.cnodes = {}
        self._adj   = {}
        for attr in ('_hud', '_overlay'):
            w = getattr(self, attr, None)
            if w:
                w.destroy()
                setattr(self, attr, None)
        self._mines_ost = None
        self._timer_ost = None

    # ── Tile construction ─────────────────────────────────────────────────────

    def _build_tiles(self):
        tmpl = make_box_np('tile_tmpl', TILE_W, TILE_W, TILE_H)
        for r in range(self.rows):
            for c in range(self.cols):
                np = tmpl.copyTo(self.board)
                np.setPos(c * SPACING, r * SPACING, HIDDEN_Z)
                np.setColor(0.42, 0.48, 0.58, 1)
                # Collision solid for mouse picking
                cn = CollisionNode(f'tile_{r}_{c}')
                cn.setIntoCollideMask(BitMask32.bit(1))
                cn.setFromCollideMask(BitMask32.allOff())
                cn.addSolid(CollisionBox(
                    Point3(0, 0, 0.05), TILE_W / 2, TILE_W / 2, TILE_H / 2 + 0.05
                ))
                self.cnodes[(r, c)] = np.attachNewNode(cn)
                self.tiles[(r, c)] = np

    # ── HUD ───────────────────────────────────────────────────────────────────

    def _build_hud(self):
        self._hud = DirectFrame(frameColor=(0, 0, 0, 0))
        self._mines_ost = OnscreenText(
            parent=self._hud,
            text=self._mines_label(),
            pos=(-1.33, 0.91), align=TextNode.ALeft,
            scale=0.072, fg=(1.0, 0.85, 0.15, 1), shadow=(0, 0, 0, 0.6),
        )
        self._timer_ost = OnscreenText(
            parent=self._hud,
            text='0:00',
            pos=(1.33, 0.91), align=TextNode.ARight,
            scale=0.072, fg=(0.85, 0.95, 1.0, 1), shadow=(0, 0, 0, 0.6),
        )
        OnscreenText(
            parent=self._hud,
            text='LMB Reveal   RMB Flag   Scroll Zoom   WASD Pan   Arrows/Alt+LMB Orbit   Tab 2D/3D   R Restart   Esc Menu   F Fullscreen',
            pos=(0, -0.94), scale=0.044,
            fg=(0.68, 0.68, 0.70, 1), shadow=(0, 0, 0, 0.5),
        )

    def _mines_label(self):
        return f'Mines: {self.mine_count - len(self.flagged)}'

    def _refresh_mines_label(self):
        if self._mines_ost:
            self._mines_ost.setText(self._mines_label())

    def _level_key(self) -> str | None:
        return LEVEL_KEYS.get((self.rows, self.cols, self.mine_count))

    def _compute_adj(self):
        """Precompute adjacent mine counts for every cell (call after mines placed)."""
        self._adj = {
            (r, c): adj_count(self.mines, self.rows, self.cols, r, c)
            for r in range(self.rows) for c in range(self.cols)
        }

    # ── Click handlers ────────────────────────────────────────────────────────

    def _on_left_click(self):
        if self._alt_held:
            self._drag_begin()
            return
        if self.game_over or self.won:
            return
        rc = self._pick()
        if rc is None:
            return
        r, c = rc

        if (r, c) in self.revealed:
            self._chord(r, c)
            return
        if (r, c) in self.flagged:
            return

        if not self.started:
            self.mines       = make_mines(self.rows, self.cols, self.mine_count, r, c)
            self.started     = True
            self._start_time = time.time()
            self._compute_adj()

        if (r, c) in self.mines:
            self.revealed.add((r, c))
            self._update_tile(r, c)
            self._explode()
        else:
            before = set(self.revealed)
            flood_reveal(self.revealed, self.mines, self.rows, self.cols, r, c)
            for pos in self.revealed - before:
                self._update_tile(*pos)
            self._check_win()

    def _on_right_click(self):
        if self.game_over or self.won:
            return
        rc = self._pick()
        if rc is None or rc in self.revealed:
            return
        r, c = rc
        if (r, c) in self.flagged:
            self.flagged.discard((r, c))
        else:
            self.flagged.add((r, c))
        self._update_tile(r, c)
        self._refresh_mines_label()

    def _chord(self, r, c):
        """Reveal un-flagged neighbours when flag count matches the number."""
        n  = self._adj.get((r, c), 0)
        nf = sum(1 for nr, nc in neighbours(self.rows, self.cols, r, c)
                 if (nr, nc) in self.flagged)
        if n != nf:
            return
        before = set(self.revealed)
        hit = False
        for nr, nc in neighbours(self.rows, self.cols, r, c):
            if (nr, nc) not in self.revealed and (nr, nc) not in self.flagged:
                if (nr, nc) in self.mines:
                    self.revealed.add((nr, nc))
                    hit = True
                else:
                    flood_reveal(self.revealed, self.mines, self.rows, self.cols, nr, nc)
        for pos in self.revealed - before:
            self._update_tile(*pos)
        if hit:
            self._explode()
        else:
            self._check_win()

    # ── Tile visuals ──────────────────────────────────────────────────────────

    def _clear_deco(self, r, c):
        if (r, c) in self.deco:
            self.deco[(r, c)].removeNode()
            del self.deco[(r, c)]

    def _update_tile(self, r, c):
        np = self.tiles.get((r, c))
        if np is None:
            return
        self._clear_deco(r, c)
        x, y = c * SPACING, r * SPACING

        if (r, c) in self.revealed:
            # Collision no longer needed — remove to speed up picking traversal
            cnp = self.cnodes.pop((r, c), None)
            if cnp:
                cnp.removeNode()

            if (r, c) in self.mines:
                # Dark red tile + red sphere
                np.setColor(0.80, 0.15, 0.10, 1)
                np.setZ(REVEALED_Z)
                sph = make_sphere_np('mine', 0.28)
                sph.setPos(x, y, REVEALED_Z + TILE_H / 2 + 0.28)
                sph.setColor(0.98, 0.06, 0.04, 1)
                sph.reparentTo(self.board)
                self.deco[(r, c)] = sph
            else:
                # Light grey revealed tile
                np.setColor(0.76, 0.80, 0.82, 1)
                np.setZ(REVEALED_Z)
                n = self._adj.get((r, c), 0)
                if n > 0:
                    color = NUM_COLORS.get(n, (0.9, 0.9, 0.9, 1))
                    tn = TextNode(f'n_{r}_{c}')
                    tn.setText(str(n))
                    tn.setAlign(TextNode.ACenter)
                    tn.setTextColor(Vec4(*color))
                    tnp = self.board.attachNewNode(tn)
                    tnp.setPos(x, y, REVEALED_Z + TILE_H / 2 + 0.02)
                    tnp.setScale(0.58)
                    tnp.setHpr(0, -90, 0)
                    tnp.setLightOff()   # text needs no lighting
                    self.deco[(r, c)] = tnp

        elif (r, c) in self.flagged:
            np.setColor(0.42, 0.48, 0.58, 1)
            np.setZ(HIDDEN_Z)
            grp = self.board.attachNewNode('flag')
            # Pole
            pole = make_box_np('pole', 0.07, 0.07, 0.52)
            pole.setPos(x, y, HIDDEN_Z + TILE_H / 2 + 0.26)
            pole.setColor(0.78, 0.74, 0.70, 1)
            pole.reparentTo(grp)
            # Flag cloth
            cloth = make_box_np('cloth', 0.32, 0.07, 0.18)
            cloth.setPos(x + 0.16, y, HIDDEN_Z + TILE_H / 2 + 0.48)
            cloth.setColor(0.95, 0.12, 0.12, 1)
            cloth.reparentTo(grp)
            self.deco[(r, c)] = grp

        else:
            # Unrevealed
            np.setColor(0.42, 0.48, 0.58, 1)
            np.setZ(HIDDEN_Z)

    def _redraw_all(self):
        for r in range(self.rows):
            for c in range(self.cols):
                self._update_tile(r, c)

    # ── Game outcomes ─────────────────────────────────────────────────────────

    def _check_win(self):
        if len(self.revealed) == self.rows * self.cols - self.mine_count:
            self.won     = True
            self._elapsed = time.time() - self._start_time if self._start_time else 0.0
            self.flagged  = set(self.mines)
            self._redraw_all()
            key       = self._level_key()
            is_record = self._hs.update(key, self._elapsed)
            best      = self._hs.best(key)
            time_str  = HighScoreManager.fmt(self._elapsed)
            lines = [(f'Time: {time_str}', (1.0, 0.92, 0.30, 1), 0.085)]
            if is_record:
                lines.append(('NEW RECORD!', (0.95, 0.85, 0.10, 1), 0.075))
            elif best is not None:
                lines.append((f'Best: {HighScoreManager.fmt(best)}', (0.65, 0.65, 0.65, 1), 0.065))
            self._show_overlay('YOU WIN!', (0.10, 0.95, 0.20, 1), lines)

    def _explode(self):
        self.game_over = True
        elapsed = time.time() - self._start_time if self._start_time else None
        for pos in self.mines:
            self.revealed.add(pos)
        self._redraw_all()
        lines = []
        if elapsed is not None:
            lines.append((f'Time: {HighScoreManager.fmt(elapsed)}', (0.9, 0.6, 0.6, 1), 0.075))
        self._show_overlay('BOOM!', (1.0, 0.18, 0.06, 1), lines)

    def _show_overlay(self, text, color, lines=None):
        if self._overlay:
            self._overlay.destroy()
        self._overlay = DirectFrame(frameColor=(0, 0, 0, 0))
        OnscreenText(
            parent=self._overlay,
            text=text, pos=(0, 0.20),
            scale=0.22, fg=color,
            shadow=(0, 0, 0, 0.85),
        )
        y = 0.02
        for line_text, line_color, line_scale in (lines or []):
            OnscreenText(
                parent=self._overlay,
                text=line_text, pos=(0, y),
                scale=line_scale, fg=line_color,
                shadow=(0, 0, 0, 0.6),
            )
            y -= line_scale * 1.7
        OnscreenText(
            parent=self._overlay,
            text='R = restart   Esc = menu',
            pos=(0, y - 0.04), scale=0.065,
            fg=(0.85, 0.85, 0.85, 1),
            shadow=(0, 0, 0, 0.6),
        )


if __name__ == '__main__':
    app = Minesweeper3D()
    app.run()
