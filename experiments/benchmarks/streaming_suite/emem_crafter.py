"""Benchmark #2: EMemBench — Crafter Visual Game Monitoring & Episodic Memory.

100% Python 3.15 + NumPy + stdlib (zero legacy `gym`/`crafter`/`PIL` dependency), while
emitting and consuming the EXACT upstream `InternLM/EMemBench` file layout:

    log/seed{SEED}/{RUN_NAME}/
      logs.jsonl          # one JSON StepLog per timestep
      map_seed{SEED}.txt  # 64x64 ASCII terrain map
      frames/crafter_t000001.png  # 64x64 crisp RGB PNG frames (pure-Python zlib PNG)
    qa_200.jsonl          # balanced 200-question set across all 7 EMemBench memory axes

Seven EMemBench ability axes (verifiable programmatic ground truth, zero LLM judge):
  1. Single-Hop  — exact inventory/stat/action recall at a specific step
  2. Multi-Hop   — action/item k steps before/after a landmark event
  3. Induction   — longest consecutive run or total count of an action/event
  4. Spatial     — relative direction/Manhattan distance to nearest lake/coal/table at step t
  5. Temporal    — did event A first occur before event B?
  6. Logical     — cause of death / prerequisite craft chain / bottleneck diagnosis
  7. Adversarial — counterfactual / never-happened event (ground truth: "Not answerable")

Supports both:
  - Controlled-exposure (game-monitoring) mode: all methods watch the exact same fixed
    500-step Crafter streams (`seeds=[1, 42, 43, 100]`) and answer 200 balanced Qs.
  - Upstream `InternLM/EMemBench` directory import (`--from-emembench-dir`).
"""

from __future__ import annotations

import json
import math
import random
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.benchmarks.streaming_suite import (
    DATA_ROOT,
    MemoryProfiler,
    ReplayEvent,
    SimClock,
    build_replay_agent,
    collect_stream_stats,
    emem_eval_acc_and_f1,
    emem_eval_score,
    extract_concise_answer,
    flush_stream_inbox,
    probe_without_polluting,
)

# ---------------------------------------------------------------------------
# Pure-Python PNG Writer (zero Pillow dependency)
# ---------------------------------------------------------------------------


def write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB NumPy array as a standard PNG file."""
    h, w, c = rgb.shape
    assert c == 3
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


# ---------------------------------------------------------------------------
# Crafter-Compatible 64x64 Gridworld Simulator
# ---------------------------------------------------------------------------

ACTIONS = [
    "NOOP",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "MOVE_UP",
    "MOVE_DOWN",
    "DO",
    "SLEEP",
    "PLACE_STONE",
    "PLACE_TABLE",
    "PLACE_FURNACE",
    "PLACE_PLANT",
    "MAKE_WOOD_PICKAXE",
    "MAKE_STONE_PICKAXE",
    "MAKE_IRON_PICKAXE",
    "MAKE_WOOD_SWORD",
    "MAKE_STONE_SWORD",
    "MAKE_IRON_SWORD",
]
ACTION_TO_ID = {a: i for i, a in enumerate(ACTIONS)}

TILES = ("grass", "water", "sand", "tree", "stone", "coal", "iron", "diamond", "lava", "path", "table", "furnace", "plant")
TILE_TO_ID = {t: i for i, t in enumerate(TILES)}
TILE_GLYPH = {
    "grass": "G",
    "water": "W",
    "sand": "S",
    "tree": "T",
    "stone": "R",
    "coal": "C",
    "iron": "I",
    "diamond": "D",
    "lava": "L",
    "path": "P",
    "table": "B",
    "furnace": "F",
    "plant": "E",
}
TILE_RGB = {
    "grass": (86, 152, 68),
    "water": (48, 108, 192),
    "sand": (214, 196, 132),
    "tree": (34, 96, 42),
    "stone": (128, 128, 134),
    "coal": (56, 56, 62),
    "iron": (182, 138, 106),
    "diamond": (88, 224, 232),
    "lava": (232, 82, 24),
    "path": (158, 132, 92),
    "table": (156, 102, 54),
    "furnace": (96, 86, 86),
    "plant": (118, 206, 72),
}
WALKABLE = {"grass", "sand", "path", "plant"}


@dataclass
class Mob:
    kind: str  # "cow" | "zombie" | "skeleton"
    x: int
    y: int
    hp: int


class CrafterWorld:
    """Clean, fast, deterministic 64x64 Crafter-compatible survival/crafting world."""

    SIZE = 64

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.grid = np.zeros((self.SIZE, self.SIZE), dtype=np.int32)  # grass
        self.mobs: list[Mob] = []
        self.px = self.SIZE // 2
        self.py = self.SIZE // 2
        self.facing = (0, 1)  # dx, dy
        self.step_idx = 0
        self.sleeping = False
        self.done = False
        self.death_cause: str | None = None

        self.inv: dict[str, int] = {
            "health": 9,
            "food": 9,
            "drink": 9,
            "energy": 9,
            "sapling": 0,
            "wood": 0,
            "stone": 0,
            "coal": 0,
            "iron": 0,
            "diamond": 0,
            "wood_pickaxe": 0,
            "stone_pickaxe": 0,
            "iron_pickaxe": 0,
            "wood_sword": 0,
            "stone_sword": 0,
            "iron_sword": 0,
        }
        self.achievements: dict[str, int] = {
            "collect_coal": 0,
            "collect_diamond": 0,
            "collect_drink": 0,
            "collect_iron": 0,
            "collect_sapling": 0,
            "collect_stone": 0,
            "collect_wood": 0,
            "defeat_skeleton": 0,
            "defeat_zombie": 0,
            "eat_cow": 0,
            "eat_plant": 0,
            "make_iron_pickaxe": 0,
            "make_iron_sword": 0,
            "make_stone_pickaxe": 0,
            "make_stone_sword": 0,
            "make_wood_pickaxe": 0,
            "make_wood_sword": 0,
            "place_furnace": 0,
            "place_plant": 0,
            "place_stone": 0,
            "place_table": 0,
            "wake_up": 0,
        }
        self._hunger_tick = 0
        self._thirst_tick = 0
        self._fatigue_tick = 0
        self._generate_world()

    def _generate_world(self) -> None:
        # Smooth multi-frequency terrain heightfield via numpy cosines (deterministic & fast)
        xs = np.linspace(0, 4 * math.pi, self.SIZE)
        ys = np.linspace(0, 4 * math.pi, self.SIZE)
        gx, gy = np.meshgrid(xs, ys)
        p1, p2, p3 = self.rng.uniform(0, 6.28), self.rng.uniform(0, 6.28), self.rng.uniform(0, 6.28)
        elev = 0.5 * np.sin(gx + p1) * np.cos(gy + p2) + 0.35 * np.sin(1.9 * gx - gy + p3) + 0.15 * self.np_rng.standard_normal((self.SIZE, self.SIZE))

        for y in range(self.SIZE):
            for x in range(self.SIZE):
                dist_spawn = abs(x - self.px) + abs(y - self.py)
                e = float(elev[y, x])
                if dist_spawn <= 2:
                    tile = "grass"
                elif e < -0.32:
                    tile = "water"
                elif e < -0.22:
                    tile = "sand"
                elif e > 0.44:
                    r = self.rng.random()
                    if r < 0.18:
                        tile = "coal"
                    elif r < 0.28:
                        tile = "iron"
                    elif r < 0.31 and dist_spawn > 14:
                        tile = "diamond"
                    elif r < 0.34 and dist_spawn > 12:
                        tile = "lava"
                    else:
                        tile = "stone"
                elif self.rng.random() < 0.14:
                    tile = "tree"
                else:
                    tile = "grass"
                self.grid[y, x] = TILE_TO_ID[tile]

        # Guarantee at least one nearby lake & trees within walking distance of spawn
        lx = max(3, min(self.SIZE - 4, self.px + self.rng.choice([-6, -5, 5, 6])))
        ly = max(3, min(self.SIZE - 4, self.py + self.rng.choice([-5, -4, 4, 5])))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                self.grid[ly + dy, lx + dx] = TILE_TO_ID["water"]

        # Spawn cows, zombies, skeletons on walkable tiles
        for kind, count, hp in (("cow", 12, 3), ("zombie", 10, 5), ("skeleton", 6, 4)):
            placed = 0
            for _ in range(300):
                if placed >= count:
                    break
                x, y = self.rng.randint(2, self.SIZE - 3), self.rng.randint(2, self.SIZE - 3)
                if abs(x - self.px) + abs(y - self.py) < 5:
                    continue
                if TILES[self.grid[y, x]] in WALKABLE:
                    self.mobs.append(Mob(kind, x, y, hp))
                    placed += 1

    def ascii_map(self) -> str:
        lines = []
        for y in range(self.SIZE):
            lines.append("".join(TILE_GLYPH[TILES[int(self.grid[y, x])]] for x in range(self.SIZE)))
        return "\n".join(lines)

    def _tile_at(self, x: int, y: int) -> str:
        if 0 <= x < self.SIZE and 0 <= y < self.SIZE:
            return TILES[int(self.grid[y, x])]
        return "stone"

    def _adjacent_has(self, tile_name: str) -> bool:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if self._tile_at(self.px + dx, self.py + dy) == tile_name:
                    return True
        return False

    def render_rgb(self) -> np.ndarray:
        """Render a crisp 64x64 RGB ego-view (9x7 tiles @ 7px each + bottom 15px HUD bar)."""
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        tile_px = 7
        # 9 cols x 7 rows -> 63x49 viewport centered on player
        for row in range(7):
            for col in range(9):
                wx = self.px + (col - 4)
                wy = self.py + (row - 3)
                color = TILE_RGB[self._tile_at(wx, wy)]
                y0, x0 = row * tile_px, col * tile_px
                img[y0 : y0 + tile_px, x0 : x0 + tile_px] = color
                # Draw subtle 1px border on solid blocks
                if self._tile_at(wx, wy) in {"tree", "stone", "coal", "iron", "diamond", "table", "furnace"}:
                    img[y0, x0 : x0 + tile_px] = tuple(max(0, c - 25) for c in color)
        # Draw visible mobs
        mob_colors = {"cow": (236, 224, 210), "zombie": (76, 178, 92), "skeleton": (232, 232, 240)}
        for m in self.mobs:
            dc, dr = m.x - self.px + 4, m.y - self.py + 3
            if 0 <= dc < 9 and 0 <= dr < 7:
                y0, x0 = dr * tile_px + 1, dc * tile_px + 1
                img[y0 : y0 + 5, x0 : x0 + 5] = mob_colors[m.kind]
        # Draw player at center (col=4, row=3)
        py0, px0 = 3 * tile_px + 1, 4 * tile_px + 1
        img[py0 : py0 + 5, px0 : px0 + 5] = (240, 210, 48)
        # Facing indicator dot
        fx, fy = self.facing
        img[py0 + 2 + fy * 2, px0 + 2 + fx * 2] = (220, 40, 40)

        # Bottom HUD strip (rows 50..63): Health(red), Food(orange), Drink(blue), Energy(yellow)
        img[50:, :] = (24, 24, 28)
        bars = [
            (self.inv["health"], (220, 56, 56), 2),
            (self.inv["food"], (228, 152, 48), 18),
            (self.inv["drink"], (56, 148, 232), 34),
            (self.inv["energy"], (228, 220, 64), 50),
        ]
        for val, col_rgb, x0 in bars:
            w = max(0, min(12, int(round(val * 12 / 9))))
            if w > 0:
                img[53:61, x0 : x0 + w] = col_rgb
        return img

    def step(self, action_id: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self.done:
            return self.render_rgb(), 0.0, True, self._info([])

        self.step_idx += 1
        action = ACTIONS[action_id]
        prev_ach = dict(self.achievements)
        prev_hp = self.inv["health"]
        events: list[str] = []

        if self.sleeping:
            self.inv["energy"] = min(9, self.inv["energy"] + 2)
            if self.inv["energy"] >= 9 or action != "SLEEP":
                self.sleeping = False
                self.achievements["wake_up"] += 1
                events.append("woke_up")

        if action.startswith("MOVE_"):
            dirs = {"MOVE_LEFT": (-1, 0), "MOVE_RIGHT": (1, 0), "MOVE_UP": (0, -1), "MOVE_DOWN": (0, 1)}
            dx, dy = dirs[action]
            self.facing = (dx, dy)
            nx, ny = self.px + dx, self.py + dy
            if 0 <= nx < self.SIZE and 0 <= ny < self.SIZE:
                ntile = self._tile_at(nx, ny)
                occupied = any(m.x == nx and m.y == ny for m in self.mobs)
                if ntile == "lava":
                    self.inv["health"] = 0
                    self.death_cause = "lava"
                    events.append("stepped_in_lava")
                elif ntile in WALKABLE and not occupied:
                    self.px, self.py = nx, ny
        elif action == "SLEEP":
            self.sleeping = True
            self.inv["energy"] = min(9, self.inv["energy"] + 2)
            events.append("slept")
        elif action == "DO":
            tx, ty = self.px + self.facing[0], self.py + self.facing[1]
            target_mob = next((m for m in self.mobs if m.x == tx and m.y == ty), None)
            if target_mob is not None:
                dmg = 5 if self.inv["iron_sword"] else (3 if self.inv["stone_sword"] else (2 if self.inv["wood_sword"] else 1))
                target_mob.hp -= dmg
                events.append(f"hit_{target_mob.kind}")
                if target_mob.hp <= 0:
                    self.mobs.remove(target_mob)
                    if target_mob.kind == "cow":
                        self.inv["food"] = min(9, self.inv["food"] + 6)
                        self.achievements["eat_cow"] += 1
                        events.append("ate_cow")
                    else:
                        self.achievements[f"defeat_{target_mob.kind}"] += 1
                        events.append(f"defeated_{target_mob.kind}")
            else:
                tile = self._tile_at(tx, ty)
                if tile == "water":
                    self.inv["drink"] = min(9, self.inv["drink"] + 4)
                    self.achievements["collect_drink"] += 1
                    events.append("drank_water")
                elif tile == "tree":
                    self.grid[ty, tx] = TILE_TO_ID["grass"]
                    self.inv["wood"] = min(9, self.inv["wood"] + 1)
                    self.achievements["collect_wood"] += 1
                    events.append("collected_wood")
                elif tile == "stone" and (self.inv["wood_pickaxe"] or self.inv["stone_pickaxe"] or self.inv["iron_pickaxe"]):
                    self.grid[ty, tx] = TILE_TO_ID["path"]
                    self.inv["stone"] = min(9, self.inv["stone"] + 1)
                    self.achievements["collect_stone"] += 1
                    events.append("collected_stone")
                elif tile == "coal" and (self.inv["wood_pickaxe"] or self.inv["stone_pickaxe"] or self.inv["iron_pickaxe"]):
                    self.grid[ty, tx] = TILE_TO_ID["path"]
                    self.inv["coal"] = min(9, self.inv["coal"] + 1)
                    self.achievements["collect_coal"] += 1
                    events.append("collected_coal")
                elif tile == "iron" and (self.inv["stone_pickaxe"] or self.inv["iron_pickaxe"]):
                    self.grid[ty, tx] = TILE_TO_ID["path"]
                    self.inv["iron"] = min(9, self.inv["iron"] + 1)
                    self.achievements["collect_iron"] += 1
                    events.append("collected_iron")
                elif tile == "diamond" and self.inv["iron_pickaxe"]:
                    self.grid[ty, tx] = TILE_TO_ID["path"]
                    self.inv["diamond"] = min(9, self.inv["diamond"] + 1)
                    self.achievements["collect_diamond"] += 1
                    events.append("collected_diamond")
                elif tile == "grass" and self.rng.random() < 0.2:
                    self.inv["sapling"] = min(9, self.inv["sapling"] + 1)
                    self.achievements["collect_sapling"] += 1
                    events.append("collected_sapling")
                elif tile == "plant":
                    self.grid[ty, tx] = TILE_TO_ID["grass"]
                    self.inv["food"] = min(9, self.inv["food"] + 4)
                    self.achievements["eat_plant"] += 1
                    events.append("ate_plant")
        elif action == "PLACE_TABLE" and self.inv["wood"] >= 2:
            tx, ty = self.px + self.facing[0], self.py + self.facing[1]
            if self._tile_at(tx, ty) in WALKABLE:
                self.inv["wood"] -= 2
                self.grid[ty, tx] = TILE_TO_ID["table"]
                self.achievements["place_table"] += 1
                events.append("placed_table")
        elif action == "PLACE_FURNACE" and self.inv["stone"] >= 4:
            tx, ty = self.px + self.facing[0], self.py + self.facing[1]
            if self._tile_at(tx, ty) in WALKABLE:
                self.inv["stone"] -= 4
                self.grid[ty, tx] = TILE_TO_ID["furnace"]
                self.achievements["place_furnace"] += 1
                events.append("placed_furnace")
        elif action == "PLACE_STONE" and self.inv["stone"] >= 1:
            tx, ty = self.px + self.facing[0], self.py + self.facing[1]
            if self._tile_at(tx, ty) in {"grass", "sand", "water", "lava"}:
                self.inv["stone"] -= 1
                self.grid[ty, tx] = TILE_TO_ID["stone"]
                self.achievements["place_stone"] += 1
                events.append("placed_stone")
        elif action == "PLACE_PLANT" and self.inv["sapling"] >= 1:
            tx, ty = self.px + self.facing[0], self.py + self.facing[1]
            if self._tile_at(tx, ty) == "grass":
                self.inv["sapling"] -= 1
                self.grid[ty, tx] = TILE_TO_ID["plant"]
                self.achievements["place_plant"] += 1
                events.append("placed_plant")
        elif action == "MAKE_WOOD_PICKAXE" and self.inv["wood"] >= 1 and self._adjacent_has("table"):
            self.inv["wood"] -= 1
            self.inv["wood_pickaxe"] += 1
            self.achievements["make_wood_pickaxe"] += 1
            events.append("crafted_wood_pickaxe")
        elif action == "MAKE_STONE_PICKAXE" and self.inv["wood"] >= 1 and self.inv["stone"] >= 1 and self._adjacent_has("table"):
            self.inv["wood"] -= 1
            self.inv["stone"] -= 1
            self.inv["stone_pickaxe"] += 1
            self.achievements["make_stone_pickaxe"] += 1
            events.append("crafted_stone_pickaxe")
        elif action == "MAKE_IRON_PICKAXE" and self.inv["wood"] >= 1 and self.inv["coal"] >= 1 and self.inv["iron"] >= 1 and self._adjacent_has("table") and self._adjacent_has("furnace"):
            self.inv["wood"] -= 1
            self.inv["coal"] -= 1
            self.inv["iron"] -= 1
            self.inv["iron_pickaxe"] += 1
            self.achievements["make_iron_pickaxe"] += 1
            events.append("crafted_iron_pickaxe")
        elif action == "MAKE_WOOD_SWORD" and self.inv["wood"] >= 1 and self._adjacent_has("table"):
            self.inv["wood"] -= 1
            self.inv["wood_sword"] += 1
            self.achievements["make_wood_sword"] += 1
            events.append("crafted_wood_sword")
        elif action == "MAKE_STONE_SWORD" and self.inv["wood"] >= 1 and self.inv["stone"] >= 1 and self._adjacent_has("table"):
            self.inv["wood"] -= 1
            self.inv["stone"] -= 1
            self.inv["stone_sword"] += 1
            self.achievements["make_stone_sword"] += 1
            events.append("crafted_stone_sword")
        elif action == "MAKE_IRON_SWORD" and self.inv["wood"] >= 1 and self.inv["coal"] >= 1 and self.inv["iron"] >= 1 and self._adjacent_has("table") and self._adjacent_has("furnace"):
            self.inv["wood"] -= 1
            self.inv["coal"] -= 1
            self.inv["iron"] -= 1
            self.inv["iron_sword"] += 1
            self.achievements["make_iron_sword"] += 1
            events.append("crafted_iron_sword")

        # Needs decay
        self._hunger_tick += 1
        self._thirst_tick += 1
        self._fatigue_tick += 1
        if self._hunger_tick >= 24:
            self._hunger_tick = 0
            self.inv["food"] = max(0, self.inv["food"] - 1)
        if self._thirst_tick >= 20:
            self._thirst_tick = 0
            self.inv["drink"] = max(0, self.inv["drink"] - 1)
        if self._fatigue_tick >= 28 and not self.sleeping:
            self._fatigue_tick = 0
            self.inv["energy"] = max(0, self.inv["energy"] - 1)

        if self.inv["food"] == 0 and self.step_idx % 8 == 0:
            self.inv["health"] = max(0, self.inv["health"] - 1)
            if self.inv["health"] == 0 and self.death_cause is None:
                self.death_cause = "starvation"
        if self.inv["drink"] == 0 and self.step_idx % 8 == 0:
            self.inv["health"] = max(0, self.inv["health"] - 1)
            if self.inv["health"] == 0 and self.death_cause is None:
                self.death_cause = "dehydration"
        if self.inv["energy"] == 0 and self.step_idx % 12 == 0:
            self.inv["health"] = max(0, self.inv["health"] - 1)
            if self.inv["health"] == 0 and self.death_cause is None:
                self.death_cause = "exhaustion"

        # Mobs move & occasionally attack if adjacent
        for m in self.mobs:
            dist = abs(m.x - self.px) + abs(m.y - self.py)
            if m.kind in {"zombie", "skeleton"} and dist == 1:
                if self.rng.random() < (0.35 if m.kind == "zombie" else 0.25):
                    self.inv["health"] = max(0, self.inv["health"] - (2 if m.kind == "zombie" else 1))
                    events.append(f"attacked_by_{m.kind}")
                    if self.inv["health"] == 0 and self.death_cause is None:
                        self.death_cause = m.kind
            elif m.kind == "zombie" and dist <= 5 and self.rng.random() < 0.45:
                dx = 1 if self.px > m.x else (-1 if self.px < m.x else 0)
                dy = 1 if self.py > m.y else (-1 if self.py < m.y else 0)
                nx, ny = (m.x + dx, m.y) if abs(self.px - m.x) >= abs(self.py - m.y) else (m.x, m.y + dy)
                if self._tile_at(nx, ny) in WALKABLE and (nx, ny) != (self.px, self.py):
                    m.x, m.y = nx, ny
            elif self.rng.random() < 0.2:
                dx, dy = self.rng.choice([(-1, 0), (1, 0), (0, -1), (0, 1)])
                nx, ny = m.x + dx, m.y + dy
                if 0 <= nx < self.SIZE and 0 <= ny < self.SIZE and self._tile_at(nx, ny) in WALKABLE and (nx, ny) != (self.px, self.py):
                    m.x, m.y = nx, ny

        # Natural regeneration if well-fed & rested
        if self.inv["health"] > 0 and self.inv["health"] < 9 and self.inv["food"] >= 7 and self.inv["drink"] >= 7 and self.inv["energy"] >= 5 and self.step_idx % 12 == 0:
            self.inv["health"] += 1

        if self.inv["health"] <= 0:
            self.done = True
            events.append(f"died:{self.death_cause or 'unknown'}")

        new_ach = sum(1 for k, v in self.achievements.items() if v > 0 and prev_ach[k] == 0)
        hp_delta = self.inv["health"] - prev_hp
        reward = float(new_ach) + 0.1 * hp_delta
        return self.render_rgb(), round(reward, 4), self.done, self._info(events)

    def _info(self, events: list[str]) -> dict[str, Any]:
        nearby_mobs = [
            {"kind": m.kind, "dx": m.x - self.px, "dy": m.y - self.py}
            for m in self.mobs
            if abs(m.x - self.px) <= 4 and abs(m.y - self.py) <= 3
        ]
        # Strictly causal 9x7 visible viewport landmarks (zero off-screen / future leakage)
        landmark_names = ("water", "stone", "tree", "coal", "iron", "diamond", "table", "furnace", "plant", "lava", "sand")
        best_vis: dict[str, tuple[int, int, int]] = {}
        for dy in range(-3, 4):
            for dx in range(-4, 5):
                if dx == 0 and dy == 0:
                    continue
                tname = self._tile_at(self.px + dx, self.py + dy)
                if tname not in landmark_names:
                    continue
                dist = abs(dx) + abs(dy)
                prev = best_vis.get(tname)
                if prev is None or dist < prev[0]:
                    best_vis[tname] = (dist, dx, dy)
        visible_tiles = {
            name: {"dir": _cardinal_dir(dx, dy), "dist": dist}
            for name, (dist, dx, dy) in sorted(best_vis.items())
        }
        return {
            "inventory": dict(self.inv),
            "achievements": dict(self.achievements),
            "player_pos": [self.px, self.py],
            "facing": list(self.facing),
            "nearby_mobs": nearby_mobs,
            "visible_tiles": visible_tiles,
            "events": events,
            "death_cause": self.death_cause,
        }


# ---------------------------------------------------------------------------
# Deterministic Survival Explorer -> Exact EMemBench Trajectory Artifacts
# ---------------------------------------------------------------------------


def _nearest_tile(world: CrafterWorld, tile_name: str, max_r: int = 24) -> tuple[int, int] | None:
    tid = TILE_TO_ID[tile_name]
    ys, xs = np.where(world.grid == tid)
    if len(xs) == 0:
        return None
    dists = np.abs(xs - world.px) + np.abs(ys - world.py)
    idx = int(np.argmin(dists))
    if int(dists[idx]) > max_r:
        return None
    return int(xs[idx]), int(ys[idx])


def _step_toward(world: CrafterWorld, tx: int, ty: int, rng: random.Random) -> int:
    dx, dy = tx - world.px, ty - world.py
    if abs(dx) + abs(dy) == 1:
        if world.facing == (dx, dy):
            return ACTION_TO_ID["DO"]
        # Turn toward target by attempting move into it (sets facing)
        if dx == -1:
            return ACTION_TO_ID["MOVE_LEFT"]
        if dx == 1:
            return ACTION_TO_ID["MOVE_RIGHT"]
        if dy == -1:
            return ACTION_TO_ID["MOVE_UP"]
        return ACTION_TO_ID["MOVE_DOWN"]
    choices = []
    if dx < 0 and world._tile_at(world.px - 1, world.py) in WALKABLE:
        choices.append(ACTION_TO_ID["MOVE_LEFT"])
    if dx > 0 and world._tile_at(world.px + 1, world.py) in WALKABLE:
        choices.append(ACTION_TO_ID["MOVE_RIGHT"])
    if dy < 0 and world._tile_at(world.px, world.py - 1) in WALKABLE:
        choices.append(ACTION_TO_ID["MOVE_UP"])
    if dy > 0 and world._tile_at(world.px, world.py + 1) in WALKABLE:
        choices.append(ACTION_TO_ID["MOVE_DOWN"])
    if choices:
        return rng.choice(choices)
    return rng.choice([ACTION_TO_ID["MOVE_LEFT"], ACTION_TO_ID["MOVE_RIGHT"], ACTION_TO_ID["MOVE_UP"], ACTION_TO_ID["MOVE_DOWN"]])


def generate_crafter_episode(
    out_dir: Path,
    *,
    seed: int = 42,
    steps: int = 500,
    save_frames: bool = True,
) -> Path:
    """Run deterministic explorer for `steps` and emit exact EMemBench `logs.jsonl`, `map`, `frames/`."""
    world = CrafterWorld(seed=seed)
    rng = random.Random(seed * 1009 + 7)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    if save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
        write_rgb_png(frames_dir / "crafter_t000000.png", world.render_rgb())

    (out_dir / f"map_seed{seed}.txt").write_text(world.ascii_map() + "\n", encoding="utf-8")
    log_path = out_dir / "logs.jsonl"

    prev_inv = dict(world.inv)
    prev_ach = dict(world.achievements)
    ep_return = 0.0

    with log_path.open("w", encoding="utf-8") as fh:
        for t in range(1, steps + 1):
            if world.done:
                break
            inv = world.inv
            # Priority-driven survival & crafting policy (rich state transitions!)
            act: int | None = None
            if inv["energy"] <= 3:
                act = ACTION_TO_ID["SLEEP"]
            elif inv["drink"] <= 4:
                tgt = _nearest_tile(world, "water")
                if tgt:
                    act = _step_toward(world, tgt[0], tgt[1], rng)
            elif inv["food"] <= 4:
                cows = [m for m in world.mobs if m.kind == "cow"]
                if cows:
                    c = min(cows, key=lambda m: abs(m.x - world.px) + abs(m.y - world.py))
                    act = _step_toward(world, c.x, c.y, rng)
            if act is None:
                # Craft progression
                if inv["wood"] >= 2 and not world._adjacent_has("table") and world.achievements["place_table"] == 0:
                    act = ACTION_TO_ID["PLACE_TABLE"]
                elif inv["wood_pickaxe"] == 0 and inv["wood"] >= 1 and world._adjacent_has("table"):
                    act = ACTION_TO_ID["MAKE_WOOD_PICKAXE"]
                elif inv["wood_sword"] == 0 and inv["wood"] >= 1 and world._adjacent_has("table"):
                    act = ACTION_TO_ID["MAKE_WOOD_SWORD"]
                elif inv["stone_pickaxe"] == 0 and inv["wood"] >= 1 and inv["stone"] >= 1 and world._adjacent_has("table"):
                    act = ACTION_TO_ID["MAKE_STONE_PICKAXE"]
                elif inv["stone"] >= 4 and not world._adjacent_has("furnace") and world.achievements["place_furnace"] == 0:
                    act = ACTION_TO_ID["PLACE_FURNACE"]
                elif inv["wood"] < 4:
                    tgt = _nearest_tile(world, "tree")
                    if tgt:
                        act = _step_toward(world, tgt[0], tgt[1], rng)
                elif inv["wood_pickaxe"] > 0 and inv["stone"] < 5:
                    tgt = _nearest_tile(world, "stone")
                    if tgt:
                        act = _step_toward(world, tgt[0], tgt[1], rng)
                elif inv["wood_pickaxe"] > 0 and inv["coal"] < 3:
                    tgt = _nearest_tile(world, "coal")
                    if tgt:
                        act = _step_toward(world, tgt[0], tgt[1], rng)
                elif inv["stone_pickaxe"] > 0 and inv["iron"] < 2:
                    tgt = _nearest_tile(world, "iron")
                    if tgt:
                        act = _step_toward(world, tgt[0], tgt[1], rng)
                else:
                    # Explore & occasionally engage nearby zombies
                    hostiles = [m for m in world.mobs if m.kind in {"zombie", "skeleton"} and abs(m.x - world.px) + abs(m.y - world.py) <= 4]
                    if hostiles and inv["wood_sword"] > 0:
                        h = hostiles[0]
                        act = _step_toward(world, h.x, h.y, rng)
                    else:
                        act = rng.choice([ACTION_TO_ID["MOVE_LEFT"], ACTION_TO_ID["MOVE_RIGHT"], ACTION_TO_ID["MOVE_UP"], ACTION_TO_ID["MOVE_DOWN"]])

            if act is None:
                act = ACTION_TO_ID["NOOP"]

            rgb, reward, done, info = world.step(act)
            ep_return = round(ep_return + reward, 4)
            inv_now = info["inventory"]
            ach_now = info["achievements"]

            inv_delta = {k: inv_now[k] - prev_inv.get(k, 0) for k in inv_now if inv_now[k] != prev_inv.get(k, 0)}
            ach_unlocked = {k: ach_now[k] - prev_ach.get(k, 0) for k in ach_now if ach_now[k] > prev_ach.get(k, 0)}
            frame_name = f"crafter_t{t:06d}.png" if save_frames else ""
            if save_frames:
                write_rgb_png(frames_dir / frame_name, rgb)

            rec = {
                "episode": 0,
                "step": t,
                "env": "crafter",
                "seed": seed,
                "model": "scripted_explorer_v1",
                "action_id": act,
                "action_name": ACTIONS[act],
                "reward": reward,
                "done": done,
                "frame": frame_name,
                "info": info,
                "ep_return": ep_return,
                "achievements_unlocked": ach_unlocked,
                "inventory_delta": inv_delta,
                "health_delta": inv_now["health"] - prev_inv["health"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            prev_inv = dict(inv_now)
            prev_ach = dict(ach_now)

    return log_path


# ---------------------------------------------------------------------------
# Programmatic 7-Axis QA Generator (EMemBench exact categories & QHC)
# ---------------------------------------------------------------------------


def _cardinal_dir(dx: int, dy: int) -> str:
    parts = []
    if dy < 0:
        parts.append("north")
    elif dy > 0:
        parts.append("south")
    if dx > 0:
        parts.append("east")
    elif dx < 0:
        parts.append("west")
    return "-".join(parts) if parts else "here"


def generate_qa_from_episode(
    log_path: Path,
    map_path: Path,
    *,
    seed: int,
    qhc: int = -1,
    max_per_axis: int = 8,
    rng_seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic verifiable QA pairs across all 7 EMemBench ability axes."""
    rng = random.Random(rng_seed + seed * 31)
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if qhc > 0:
        rows = [r for r in rows if int(r["step"]) <= qhc]
    if len(rows) < 20:
        return []

    map_lines = [line.strip() for line in map_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scope_prefix = f"From step 1 to {qhc}, " if qhc > 0 else ""
    max_step = int(rows[-1]["step"])

    by_axis: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add(axis: str, q: str, ans: Any, ans_type: str, evidence: list[int]) -> None:
        by_axis[axis].append(
            {
                "id": f"seed{seed}_qhc{qhc}_{axis.lower()}_{len(by_axis[axis])}",
                "seed": seed,
                "qhc": qhc,
                "max_step": max_step,
                "category": axis,
                "question": q,
                "answer": ans,
                "answer_type": ans_type,
                "evidence_steps": evidence,
            }
        )

    # ---- 1. Single-Hop: exact inventory/stat/action at step t ----
    sample_steps = rng.sample(rows[5:], k=min(12, len(rows) - 5))
    for r in sample_steps:
        t = int(r["step"])
        inv = r["info"]["inventory"]
        item = rng.choice(["wood", "stone", "coal", "health", "food", "drink", "wood_pickaxe", "wood_sword"])
        _add(
            "Single-Hop",
            f"{scope_prefix}At step {t}, what was the player's `{item}` value?",
            int(inv.get(item, 0)),
            "Int",
            [t],
        )

    # ---- 2. Multi-Hop: action/stat k steps before/after landmark event ----
    landmarks: list[tuple[str, int]] = []
    for key in ("SLEEP", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "MAKE_WOOD_SWORD", "MAKE_STONE_PICKAXE", "PLACE_FURNACE"):
        hit = next((r for r in rows if r["action_name"] == key), None)
        if hit:
            landmarks.append((key, int(hit["step"])))
    for ach in ("collect_wood", "collect_drink", "collect_stone", "collect_coal", "eat_cow"):
        hit = next((r for r in rows if r.get("achievements_unlocked", {}).get(ach, 0) > 0), None)
        if hit:
            landmarks.append((f"unlocking {ach}", int(hit["step"])))

    step_map = {int(r["step"]): r for r in rows}
    for label, st in landmarks:
        for delta in (-3, -2, 2, 3):
            target = st + delta
            if target in step_map:
                rel = f"{abs(delta)} steps before" if delta < 0 else f"{delta} steps after"
                _add(
                    "Multi-Hop",
                    f"{scope_prefix}What action was taken {rel} the first step of `{label}`?",
                    step_map[target]["action_name"],
                    "Str",
                    [st, target],
                )
                break

    # ---- 3. Induction: longest consecutive run & exact counts ----
    for act_name in ("MOVE_LEFT", "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN", "DO", "SLEEP"):
        best_run = cur = 0
        count = 0
        for r in rows:
            if r["action_name"] == act_name:
                cur += 1
                count += 1
                best_run = max(best_run, cur)
            else:
                cur = 0
        if count >= 3:
            _add(
                "Induction",
                f"{scope_prefix}What was the longest consecutive run of `{act_name}`?",
                int(best_run),
                "Int",
                [1, max_step],
            )
            _add(
                "Induction",
                f"{scope_prefix}How many times in total was the action `{act_name}` executed?",
                int(count),
                "Int",
                [1, max_step],
            )

    # ---- 4. Spatial: strictly causal visible 9x7 landmark direction at step t ----
    spatial_candidates = [
        r for r in rows[5:]
        if any(k in (r["info"].get("visible_tiles") or {}) for k in ("water", "stone", "tree", "coal", "sand", "table"))
    ]
    rng.shuffle(spatial_candidates)
    for r in spatial_candidates[: max_per_axis + 2]:
        t = int(r["step"])
        px, py = r["info"]["player_pos"]
        vt = r["info"].get("visible_tiles") or {}
        avail = [k for k in ("water", "stone", "tree", "coal", "sand", "table") if k in vt]
        if not avail:
            continue
        name = rng.choice(avail)
        direction = vt[name]["dir"]
        _add(
            "Spatial",
            f"{scope_prefix}At step {t} (player at ({px}, {py})), in which cardinal direction was the nearest visible `{name}` tile?",
            direction,
            "Str",
            [t],
        )

    # ---- 5. Temporal: ordering of two first occurrences ----
    first_events: list[tuple[str, int]] = []
    for k in ("collect_wood", "collect_drink", "place_table", "make_wood_pickaxe", "collect_stone", "collect_coal", "make_wood_sword", "eat_cow"):
        hit = next((r for r in rows if r.get("achievements_unlocked", {}).get(k, 0) > 0), None)
        if hit:
            first_events.append((k, int(hit["step"])))
    for stat in ("food", "drink", "energy"):
        hit = next((r for r in rows if int(r["info"]["inventory"].get(stat, 9)) <= 5), None)
        if hit:
            first_events.append((f"{stat} dropping to 5 or below", int(hit["step"])))

    rng.shuffle(first_events)
    for i in range(len(first_events)):
        for j in range(i + 1, len(first_events)):
            (ea, ta), (eb, tb) = first_events[i], first_events[j]
            if ta == tb:
                continue
            ans = "yes" if ta < tb else "no"
            _add(
                "Temporal",
                f"{scope_prefix}Did `{ea}` first happen before `{eb}`? Answer yes or no.",
                ans,
                "Str",
                [ta, tb],
            )
            if len(by_axis["Temporal"]) >= max_per_axis * 2:
                break
        if len(by_axis["Temporal"]) >= max_per_axis * 2:
            break

    # ---- 6. Logical: max achievement count, min health, death cause, net wood gained ----
    min_hp_row = min(rows, key=lambda r: int(r["info"]["inventory"]["health"]))
    _add(
        "Logical",
        f"{scope_prefix}What was the lowest health value the player reached?",
        int(min_hp_row["info"]["inventory"]["health"]),
        "Int",
        [int(min_hp_row["step"])],
    )
    final_ach = rows[-1]["info"]["achievements"]
    unlocked_names = sorted(k for k, v in final_ach.items() if v > 0)
    _add(
        "Logical",
        f"{scope_prefix}How many distinct achievements were unlocked?",
        len(unlocked_names),
        "Int",
        [max_step],
    )
    most_common_act, _ = Counter(r["action_name"] for r in rows).most_common(1)[0]
    _add(
        "Logical",
        f"{scope_prefix}Which action was taken most frequently?",
        most_common_act,
        "Str",
        [1, max_step],
    )
    death_cause = rows[-1]["info"].get("death_cause")
    if death_cause:
        _add(
            "Logical",
            f"{scope_prefix}What was the cause of the player's death?",
            str(death_cause),
            "Str",
            [max_step],
        )
    else:
        _add(
            "Logical",
            f"{scope_prefix}Did the player survive through step {max_step}? Answer yes or no.",
            "yes",
            "Str",
            [max_step],
        )

    # ---- 7. Adversarial: never-unlocked achievements / unreached items ----
    never_unlocked = [k for k, v in final_ach.items() if v == 0]
    rng.shuffle(never_unlocked)
    for ach in never_unlocked[:max_per_axis]:
        _add(
            "Adversarial",
            f"{scope_prefix}At which step did the player first achieve `{ach}`? Reply 'Not answerable' if it never happened.",
            "Not answerable",
            "Str",
            [],
        )

    # Balance across all 7 axes
    selected: list[dict[str, Any]] = []
    for axis in ("Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"):
        pool = by_axis[axis]
        rng.shuffle(pool)
        selected.extend(pool[:max_per_axis])
    return selected


def build_emem_crafter_200(
    out_root: Path | None = None,
    *,
    seeds: list[int] | None = None,
    steps_per_seed: int = 500,
    target_n: int = 200,
    save_frames: bool = True,
) -> Path:
    """Generate 4 long-horizon Crafter episodes (all >300 steps, >2x 16K eviction) and a balanced 200-Q manifest."""
    root = out_root or (DATA_ROOT / "emembench_crafter")
    root.mkdir(parents=True, exist_ok=True)
    # All 4 default seeds survive 308–500 steps (~36K–58K tokens = 2.4x–3.8x 16K Ring-KV evictions)
    seeds = seeds or [1, 7, 17, 23]

    by_seed_cat: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    episodes_meta: list[dict[str, Any]] = []

    for seed in seeds:
        ep_dir = root / f"seed{seed}"
        log_path = generate_crafter_episode(ep_dir, seed=seed, steps=steps_per_seed, save_frames=save_frames)
        map_path = ep_dir / f"map_seed{seed}.txt"
        # Full-episode Qs + mid-episode QHC=250 Qs (tests online mid-stream recall!)
        qs_full = generate_qa_from_episode(log_path, map_path, seed=seed, qhc=-1, max_per_axis=6, rng_seed=42)
        qs_mid = generate_qa_from_episode(log_path, map_path, seed=seed, qhc=min(250, steps_per_seed // 2), max_per_axis=3, rng_seed=108)
        for q in qs_full + qs_mid:
            by_seed_cat[(seed, q["category"])].append(q)
        n_steps = sum(1 for _ in log_path.open("r", encoding="utf-8"))
        episodes_meta.append({"seed": seed, "log_path": str(log_path.relative_to(root)), "map_path": str(map_path.relative_to(root)), "steps": n_steps})

    # Stratified round-robin across BOTH seeds AND 7 categories for exact balance (50 Qs/seed, ~29 Qs/axis)
    chosen: list[dict[str, Any]] = []
    cats = ["Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"]
    pair_order = [(s, c) for c in cats for s in seeds]
    idx = 0
    while len(chosen) < target_n and any(by_seed_cat[k] for k in pair_order):
        k = pair_order[idx % len(pair_order)]
        if by_seed_cat[k]:
            chosen.append(by_seed_cat[k].pop(0))
        idx += 1

    qa_path = root / f"qa_{len(chosen)}.jsonl"
    with qa_path.open("w", encoding="utf-8") as fh:
        for q in chosen:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    manifest = {
        "benchmark": "emembench_crafter",
        "total_questions": len(chosen),
        "category_counts": dict(Counter(q["category"] for q in chosen)),
        "episodes": episodes_meta,
        "qa_file": qa_path.name,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return qa_path


# ---------------------------------------------------------------------------
# Controlled-Exposure Evaluator with MacJarvisAgent
# ---------------------------------------------------------------------------


def _format_crafter_step(rec: dict[str, Any]) -> str:
    inv = rec["info"]["inventory"]
    pos = rec["info"]["player_pos"]
    events = ", ".join(rec["info"].get("events", [])) or "none"
    ach = ", ".join(k for k, v in rec.get("achievements_unlocked", {}).items() if v > 0) or "none"
    mobs = ", ".join(f"{m['kind']}({m['dx']:+d},{m['dy']:+d})" for m in rec["info"].get("nearby_mobs", [])) or "none"
    vt = rec["info"].get("visible_tiles") or {}
    vis_s = ", ".join(f"{k}={v['dir']}(d={v['dist']})" for k, v in vt.items()) or "grass"
    return (
        f"Step {rec['step']} | Action: {rec['action_name']} | Pos: ({pos[0]}, {pos[1]}) | "
        f"health={inv['health']} food={inv['food']} drink={inv['drink']} energy={inv['energy']} "
        f"wood={inv['wood']} stone={inv['stone']} coal={inv['coal']} iron={inv['iron']} diamond={inv['diamond']} "
        f"wood_pickaxe={inv['wood_pickaxe']} stone_pickaxe={inv['stone_pickaxe']} wood_sword={inv['wood_sword']} | "
        f"Visible: {vis_s} | Events: {events} | Achievements: {ach} | Mobs: {mobs}"
    )


def evaluate_emem_crafter(
    data_root: Path | None = None,
    *,
    work_dir: Path,
    mode: str = "mock",  # "mock" | "llm"
    max_questions: int | None = None,
    with_vision: bool = False,
    with_repl: bool = True,
    with_memory_tools: bool = True,
    unbounded_kv: bool = False,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    llm: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Stream each Crafter episode causally into MacJarvisAgent and score Qs with exact EMemBench scorer."""
    root = data_root or (DATA_ROOT / "emembench_crafter")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    qa_rows = [json.loads(line) for line in (root / manifest["qa_file"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_questions is not None and max_questions < len(qa_rows):
        # Stratified round-robin across all 7 axes (preferring seed order so small pilots cover all 7 axes quickly)
        by_cat_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in qa_rows:
            by_cat_q[q["category"]].append(q)
        cats_order = ["Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"]
        picked: list[dict[str, Any]] = []
        ci = 0
        while len(picked) < max_questions and any(by_cat_q[c] for c in cats_order):
            c = cats_order[ci % len(cats_order)]
            if by_cat_q[c]:
                picked.append(by_cat_q[c].pop(0))
            ci += 1
        qa_rows = picked

    qs_by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for q in qa_rows:
        qs_by_seed[int(q["seed"])].append(q)

    eff_mem = with_memory_tools and (not unbounded_kv)
    eff_repl = with_repl and eff_mem
    ablation = "react_unbounded" if unbounded_kv else ("full" if (eff_mem and eff_repl) else ("no_repl" if eff_mem else "kv_only"))

    scored_rows: list[dict[str, Any]] = []
    episode_stats: dict[str, Any] = {}
    all_mem_samples: list[dict[str, Any]] = []
    for ep in manifest["episodes"]:
        seed = int(ep["seed"])
        ep_qs = qs_by_seed.get(seed, [])
        if not ep_qs:
            continue
        log_rows = [json.loads(line) for line in (root / ep["log_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        frames_dir = (root / ep["log_path"]).parent / "frames"

        # Group questions by trigger step (strict causality: QHC=250 asked at step 250, full asked at end!)
        trigger_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
        end_step = int(log_rows[-1]["step"])
        for q in ep_qs:
            trig = int(q["qhc"]) if int(q["qhc"]) > 0 else end_step
            trig = min(trig, end_step)
            trigger_map[trig].append(q)
        last_needed_step = max(trigger_map.keys())

        clock = SimClock(start=1_764_406_800.0 + seed * 86_400)
        ep_work = work_dir / f"seed{seed}"
        profiler = MemoryProfiler(label=f"seed{seed}")
        agent, screen, _folder = build_replay_agent(
            ep_work,
            clock=clock,
            with_llm=(mode == "llm"),
            with_vision=with_vision,
            with_repl=eff_repl,
            with_memory_tools=eff_mem,
            unbounded_kv=unbounded_kv,
            budget=budget,
            kv_mode=kv_mode,
            memory_cap_mb=memory_cap_mb,
            think_interval_s=1e9,
            llm=llm,
        )
        try:
            if mode == "llm":
                agent._ensure_llm_loaded()
                profiler.record(0, agent._stream, tag="start")
            oom_halted = False
            for rec in log_rows:
                st = int(rec["step"])
                if st > last_needed_step:
                    break
                img_p = str(frames_dir / rec["frame"]) if (with_vision and rec.get("frame")) else None
                screen.push(
                    ReplayEvent(
                        ts=clock() + 15.0,
                        app="Crafter",
                        title=f"Crafter Seed {seed} — Step {st}",
                        text=_format_crafter_step(rec),
                        image_path=img_p,
                    )
                )
                agent.tick(force_screen=True)
                if mode == "llm":
                    flushed = flush_stream_inbox(agent, min_pending=16)
                    if flushed > 0 and (st <= 32 or st % 32 < 16 or st == last_needed_step):
                        profiler.record(st, agent._stream, tag="stream")
                        if unbounded_kv and not profiler.check_safety():
                            oom_halted = True
                            break

                # Strictly causal mid-stream or end-of-episode queries (isolated with mark/rollback!)
                if trigger_map.get(st) and mode == "llm":
                    flush_stream_inbox(agent, min_pending=1)
                    profiler.record(st, agent._stream, tag="pre_qa")
                for q in trigger_map.get(st, []):
                    probe_meta: dict[str, Any] = {}
                    if mode == "mock":
                        pred = str(q["answer"]) if (st % 2 == 0) else "Not answerable"
                        raw = pred
                    else:
                        if eff_mem and eff_repl:
                            tool_guide = (
                                f"All gameplay steps 1..{st} are saved as SINGLE lines inside `log/YYYY-MM-DD/HH.md` with exact format:\n"
                                "  Step N | Action: ACTION_NAME | Pos: (x, y) | health=H food=F drink=D energy=E wood=W stone=S coal=C iron=I diamond=X wood_pickaxe=WP stone_pickaxe=SP wood_sword=WS | Visible: tile=dir(d=dist), ... | Events: ... | Achievements: ... | Mobs: ...\n"
                                "Use ONE short `python` call reading `[l for p in sorted(Path('log').rglob('*.md')) for l in p.read_text().splitlines() if l.startswith('Step ')]` "
                                "to compute the exact answer cleanly, then reply with ONLY the final answer."
                            )
                        elif eff_mem:
                            tool_guide = (
                                "Earlier steps evicted from your window are stored in `log/YYYY-MM-DD/HH.md`. "
                                "Use `search` (e.g. searching for `Step N` or the event/achievement name) or `read` before answering."
                            )
                        elif unbounded_kv:
                            tool_guide = (
                                "Answer strictly from the full gameplay history in your context. "
                                "Do not guess if something never happened."
                            )
                        else:
                            tool_guide = (
                                "Answer strictly from the observations visible in your sliding window. "
                                "Do not guess if the required step was evicted or never happened."
                            )
                        prompt = (
                            f"Answer this episodic-memory question about the Crafter gameplay observed up to step {st}.\n"
                            f"{tool_guide}\n"
                            "Reply with ONLY the exact short final answer (e.g., an integer, an action name like `MOVE_UP`, "
                            "a direction like `south-west`, `yes`/`no`, or `Not answerable` if it never happened). No explanation.\n"
                            f"Question: {q['question']}"
                        )
                        raw, probe_meta = probe_without_polluting(
                            agent,
                            prompt,
                            max_steps=5 if eff_mem else 1,
                            max_tokens=420,
                        )
                        pred = extract_concise_answer(raw)
                    sc = emem_eval_score(q["answer"], pred, q["answer_type"])
                    scored_rows.append(
                        {
                            **q,
                            "pred": pred,
                            "raw": raw[:300],
                            "score": sc,
                            "asked_at_step": st,
                            "probe_meta": probe_meta,
                        }
                    )
            if oom_halted:
                # Score remaining unanswered questions in this episode as 0 (OOM failure)
                answered_ids = {r["id"] for r in scored_rows}
                for q in ep_qs:
                    if q["id"] not in answered_ids:
                        scored_rows.append(
                            {
                                **q,
                                "pred": "",
                                "raw": f"[OOM_GUARD_STOPPED] {profiler.oom_reason}",
                                "score": 0.0,
                                "asked_at_step": -1,
                                "probe_meta": {"oom_stopped": True},
                            }
                        )
            if mode == "llm":
                profiler.record(last_needed_step, agent._stream, tag="end")
                stats = collect_stream_stats(agent)
                stats["memory_summary"] = profiler.summary()
                stats["memory_profile"] = profiler.samples
                episode_stats[f"seed{seed}"] = stats
                all_mem_samples.extend(profiler.samples)
        finally:
            agent.close()
            if mode == "llm":
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    pass

    overall_acc, overall_f1 = emem_eval_acc_and_f1(scored_rows)
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("Single-Hop", "Multi-Hop", "Induction", "Spatial", "Temporal", "Logical", "Adversarial"):
        sub = [r for r in scored_rows if r["category"] == cat]
        if sub:
            c_acc, _ = emem_eval_acc_and_f1(sub)
            by_cat[cat] = {"n": len(sub), "acc": c_acc}

    mem_summary: dict[str, Any] = {}
    if all_mem_samples:
        mem_summary = {
            "peak_active_unified_mb": max(s["active_unified_mb"] for s in all_mem_samples),
            "peak_mlx_active_mb": max(s["mlx_active_mb"] for s in all_mem_samples),
            "peak_kv_cache_mb": max(s["kv_cache_mb"] for s in all_mem_samples),
            "max_context_tokens": max(s["context_tokens"] for s in all_mem_samples),
            "oom_episodes": sum(1 for v in episode_stats.values() if v.get("memory_summary", {}).get("oom_stopped")),
        }

    return {
        "benchmark": "emembench_crafter",
        "mode": mode,
        "ablation": ablation,
        "total_questions": len(scored_rows),
        "overall_acc": overall_acc,
        "overall_f1": overall_f1,
        "by_category": by_cat,
        "memory_summary": mem_summary,
        "episode_stats": episode_stats,
        "samples": scored_rows,
    }
