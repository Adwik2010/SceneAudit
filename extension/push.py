"""Headless PushT-v1 adapter. See PUSH.md for provenance and protocol.

Adapted from stable-worldmodel 21446f1ede6d5284e981bd7b47f432b994e6d812.
MIT License

Copyright (c) 2026 GalilAI-group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import os
from collections.abc import Sequence

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from pymunk.space_debug_draw_options import SpaceDebugColor
from pymunk.vec2d import Vec2d

ACTION_MEAN = np.array([-0.007812564379916172, 0.006860687229453032])
ACTION_STD = np.array([0.20846744284501714, 0.20674862637362224])


positive_y_is_up: bool = False


class DrawOptions(pymunk.SpaceDebugDrawOptions):
    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        super().__init__()

    def draw_circle(
        self,
        pos: Vec2d,
        angle: float,
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p = to_pygame(pos, self.surface)

        pygame.draw.circle(
            self.surface, fill_color.as_int(), p, round(radius), 0
        )
        pygame.draw.circle(
            self.surface,
            light_color(fill_color).as_int(),
            p,
            round(radius - 4),
            0,
        )

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        pygame.draw.aalines(self.surface, color.as_int(), False, [p1, p2])

    def draw_fat_segment(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        r = round(max(1, radius * 2))
        pygame.draw.lines(
            self.surface, fill_color.as_int(), False, [p1, p2], r
        )
        if r > 2:
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:
                return
            scale = (
                radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            )
            orthog[0] = round(orthog[0] * scale)
            orthog[1] = round(orthog[1] * scale)
            points = [
                (p1[0] - orthog[0], p1[1] - orthog[1]),
                (p1[0] + orthog[0], p1[1] + orthog[1]),
                (p2[0] + orthog[0], p2[1] + orthog[1]),
                (p2[0] - orthog[0], p2[1] - orthog[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p1[0]), round(p1[1])),
                round(radius),
            )
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p2[0]), round(p2[1])),
                round(radius),
            )

    def draw_polygon(
        self,
        verts: Sequence[tuple[float, float]],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        ps = [to_pygame(v, self.surface) for v in verts]
        ps += [ps[0]]

        radius = 2
        pygame.draw.polygon(self.surface, light_color(fill_color).as_int(), ps)

        if radius > 0:
            for i in range(len(verts)):
                a = verts[i]
                b = verts[(i + 1) % len(verts)]
                self.draw_fat_segment(a, b, radius, fill_color, fill_color)

    def draw_dot(
        self, size: float, pos: tuple[float, float], color: SpaceDebugColor
    ) -> None:
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), p, round(size), 0)


def to_pygame(
    p: tuple[float, float], surface: pygame.Surface
) -> tuple[int, int]:
    """Convenience method to convert pymunk coordinates to pygame surface
    local coordinates.

    Note that in case positive_y_is_up is False, this function won't actually do
    anything except converting the point to integers.
    """
    if positive_y_is_up:
        return round(p[0]), surface.get_height() - round(p[1])
    else:
        return round(p[0]), round(p[1])


def light_color(color: SpaceDebugColor):
    color = np.minimum(
        1.2 * np.float32([color.r, color.g, color.b, color.a]),
        np.float32([255]),
    )
    color = SpaceDebugColor(r=color[0], g=color[1], b=color[2], a=color[3])
    return color



# OpenCV INTER_LINEAR fixed-point arithmetic for a 512 -> 224 uint8 image.
_p = (np.arange(224) + .5) * (512 / 224) - .5
_i = np.floor(_p).astype(int)
_b = np.rint((_p - _i) * 2048).astype(np.int32)
_a = 2048 - _b


def _resize(img):
    x = img[:, _i] * _a[None, :, None] + img[:, _i+1] * _b[None, :, None]
    z = (((x[_i] >> 4) * _a[:, None, None]) >> 16)
    z += (((x[_i+1] >> 4) * _b[:, None, None]) >> 16)
    return ((z + 2) >> 2).astype(np.uint8)


class _World:
    def __init__(self, state, advance=True):
        px, py, bx, by, theta, vx, vy = np.asarray(state, dtype=float).tolist()
        space = self.space = pymunk.Space()
        space.gravity = 0, 0
        space.damping = 0
        corners = [(5, 506), (5, 5), (506, 5), (506, 506)]
        for start, end in zip(corners, corners[1:] + corners[:1]):
            wall = pymunk.Segment(space.static_body, start, end, 2)
            wall.color = pygame.Color("LightGray")
            space.add(wall)
        agent = self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        agent.position = px, py
        agent.velocity = vx, vy
        agent.friction = 1
        circle = pymunk.Circle(agent, 15)
        circle.color = pygame.Color("RoyalBlue")
        space.add(agent, circle)
        bar = [(-60, 30), (60, 30), (60, 0), (-60, 0)]
        stem = [(-15, 30), (-15, 120), (15, 120), (15, 30)]
        # Upstream intentionally reproduced, including using the bar twice.
        block = self.block = pymunk.Body(1, 2 * pymunk.moment_for_poly(1, bar))
        s1, s2 = pymunk.Poly(block, bar), pymunk.Poly(block, stem)
        s1.color = s2.color = pygame.Color("LightSlateGray")
        block.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
        block.angle = theta
        block.position = bx, by
        block.friction = 1
        space.add(block, s1, s2)
        if advance:  # upstream _set_state integration tick
            space.step(.01)

    def obs(self):
        return np.asarray((*self.agent.position, *self.block.position,
                           self.block.angle % (2*np.pi), *self.agent.velocity))

    def step(self, action):
        agent = self.agent
        target = agent.position + action * 100
        for _ in range(10):
            acceleration = 100 * (target - agent.position) + 20 * (Vec2d(0, 0) - agent.velocity)
            agent.velocity += acceleration * .01
            self.space.step(.01)
        return self.obs()

    def image(self):
        canvas = pygame.Surface((512, 512))
        canvas.fill("white")
        goal = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        goal.position, goal.angle = (256, 256), np.pi/4
        for shape in self.block.shapes:
            ps = [pymunk.pygame_util.to_pygame(goal.local_to_world(v), canvas)
                  for v in shape.get_vertices()]
            pygame.draw.polygon(canvas, "LightGreen", ps + [ps[0]])
        self.space.debug_draw(DrawOptions(canvas))
        return _resize(np.asarray(pygame.surfarray.pixels3d(canvas)).transpose(1, 0, 2))


def sample(seed: int):
    """Generate a scene center and reference direction, independently of actions."""
    rng = np.random.default_rng(seed)
    return np.r_[rng.uniform(208, 304, 2), rng.uniform(0, 2*np.pi)]


def _rotate(points, theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def starts(spec):
    """Fixed block, varied pusher. Center lies 35 pixels from nearest T edge."""
    points = [(-95, 15), (95, 15), (0, -35), (0, 155)]
    return np.asarray([np.r_[spec[:2] + p, spec, 0., 0.] for p in _rotate(points, spec[2])])


def block_starts(spec):
    """Fixed pusher, four T poses around it, 20 px surface gap at reset."""
    p = spec[:2]
    angles = (spec[2] + np.arange(4) * np.pi/2) % (2*np.pi)
    return np.asarray([np.r_[p, p + _rotate([0, 35], a), a, 0., 0.] for a in angles])


def render(spec, state):
    """Render recorded state exactly, with no extra integration step."""
    return _World(state, advance=False).image()


def trajectory(spec, state, actions):
    """Post-step states, excluding the starting observation. No automatic termination."""
    env = _World(state)
    return np.asarray([env.step(a) for a in np.asarray(actions)]).reshape(-1, 7)


def rollout(spec, state, actions):
    env = _World(state)
    for action in np.asarray(actions):
        env.step(action)
    return env.obs(), env.image()


def distance(state, target):
    """Largest tolerance-normalized error. Supports (...,7) states."""
    d = np.asarray(state, dtype=float) - np.asarray(target, dtype=float)
    angle = np.abs(d[..., 4]) % (2*np.pi)
    return np.maximum(np.linalg.norm(d[..., :4], axis=-1)/20,
                      np.minimum(angle, 2*np.pi-angle)/(np.pi/9))


def success(state, target):
    return distance(state, target) < 1

