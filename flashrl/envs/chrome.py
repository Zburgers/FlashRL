"""Chrome's own ``chrome://dino`` game as a fast, repeatable learning environment.

``ChromeDino`` runs whole batches of play inside the page, which is what training uses.
``ChromeDinoEnv`` is the ordinary one-step-at-a-time Gymnasium interface.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
from importlib.resources import files
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from flashrl.schemas import ACTION_NAMES, OBSERVATION_NAMES

URL = "chrome://dino/"
OBS_SIZE = len(OBSERVATION_NAMES)
# Rows and columns of what a pixel agent sees. bridge.js makes the picture.
VIEW_SHAPE = (25, 80)
FRAME_SKIP = 3
FRAMES_PER_SECOND = 60
TEN_MINUTES = 10 * 60 * FRAMES_PER_SECOND
DEFAULT_REWARD = {"alive": 0.02, "crash": -1.0, "jump": 0.0}
GAME_START = {"probability": 0.0, "skipIntro": False}


class Rollout(NamedTuple):
    """One page's consecutive decisions."""

    obs: np.ndarray
    next_obs: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    score: np.ndarray
    frames: np.ndarray
    cleared: np.ndarray
    # What the agent saw before each decision, for pixel agents only.
    views: np.ndarray | None = None


def decode_rollout(answer: list[str]) -> Rollout:
    numbers, pixels = (base64.b64decode(text) for text in answer)
    table = np.frombuffer(numbers, dtype=np.float32).reshape(-1, 2 * OBS_SIZE + 7)
    rest = table[:, 2 * OBS_SIZE :]
    return Rollout(
        obs=table[:, :OBS_SIZE],
        next_obs=table[:, OBS_SIZE : 2 * OBS_SIZE],
        action=rest[:, 0].astype(np.int64),
        reward=rest[:, 1],
        terminated=rest[:, 2] > 0,
        truncated=rest[:, 3] > 0,
        score=rest[:, 4],
        frames=rest[:, 5],
        cleared=rest[:, 6],
        views=np.frombuffer(pixels, dtype=np.uint8).reshape(-1, *VIEW_SHAPE) if pixels else None,
    )


class ChromeDino:
    """Chrome with one or more independent copies of the real game.

    With ``live`` the game runs by itself at normal speed, and only ``watch`` can be used.
    """

    def __init__(self, pages: int = 1, *, live: bool = False, headless: bool = True) -> None:
        self.live = live
        self._loop = asyncio.new_event_loop()
        self._playwright = None
        self._browser = None
        self._pages: list[Any] = []
        try:
            self._run(self._open(pages, headless))
        except BaseException:
            self.close()
            raise

    def _run(self, awaitable):
        return self._loop.run_until_complete(awaitable)

    async def _open(self, pages: int, headless: bool) -> None:
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(channel="chrome", headless=headless)
        self.browser_version = self._browser.version
        self._pages = [await self._open_page() for _ in range(pages)]

    async def _open_page(self):
        from playwright.async_api import Error

        page = await self._browser.new_page(viewport={"width": 800, "height": 400})
        if self.live:
            await self._connect_keyboard(page)
        bridge = files("flashrl.envs").joinpath("bridge.js").read_text(encoding="utf-8")
        try:
            await page.goto(URL)
        except Error as error:
            # Chrome serves the game as its "you are offline" page, so this error is success.
            if "ERR_INTERNET_DISCONNECTED" not in str(error):
                raise
        last_error: Error | None = None
        for _ in range(200):
            try:
                if page.url.startswith("chrome-error:"):
                    await page.evaluate(bridge, self.live)
                    return page
            except Error as error:
                last_error = error
            await asyncio.sleep(0.05)
        raise RuntimeError(f"chrome://dino did not become ready: {last_error}")

    async def _connect_keyboard(self, page) -> None:
        """Let the page ask for real key presses, which Chrome delivers like a person's."""

        order = asyncio.Lock()

        async def press(_source, names: list[str]) -> None:
            async with order:
                for name in names:
                    if name == "jump":
                        await page.keyboard.press("Space")
                    elif name == "duck":
                        await page.keyboard.down("ArrowDown")
                    else:
                        await page.keyboard.up("ArrowDown")

        await page.expose_binding("flashrlKeys", press)

    def __len__(self) -> int:
        return len(self._pages)

    def call(self, page: int, expression: str, argument: Any = None) -> Any:
        return self._run(self._pages[page].evaluate(expression, argument))

    def rollout(
        self,
        policy: dict[str, Any],
        steps: int,
        *,
        seed: int,
        max_frames: int = TEN_MINUTES,
        reward: dict[str, float] = DEFAULT_REWARD,
        start: dict[str, Any] = GAME_START,
        frame_skip: int = FRAME_SKIP,
    ) -> list[Rollout]:
        """Continue every page's stream of play for ``steps`` decisions."""

        async def collect():
            return await asyncio.gather(
                *(
                    page.evaluate(
                        "options => flashrl.rollout(options)",
                        {
                            "spec": policy,
                            "steps": steps,
                            "seed": training_stream_seed(seed, index),
                            "frameSkip": frame_skip,
                            "maxFrames": max_frames,
                            "reward": reward,
                            "start": start,
                        },
                    )
                    for index, page in enumerate(self._pages)
                )
            )

        return [decode_rollout(answer) for answer in self._run(collect())]

    def evaluate(
        self,
        policy: dict[str, Any],
        seeds: Sequence[int],
        *,
        max_frames: int = TEN_MINUTES,
        frame_skip: int = FRAME_SKIP,
    ) -> list[dict[str, Any]]:
        """Play one normal game per seed and return the results in seed order."""

        async def play():
            return await asyncio.gather(
                *(
                    page.evaluate(
                        "options => flashrl.evaluate(options)",
                        {
                            "spec": policy,
                            "seeds": list(seeds[index :: len(self._pages)]),
                            "frameSkip": frame_skip,
                            "maxFrames": max_frames,
                        },
                    )
                    for index, page in enumerate(self._pages)
                )
            )

        by_seed = {row["seed"]: row for rows in self._run(play()) for row in rows}
        return [by_seed[seed] for seed in seeds]

    def watch(self, policy: dict[str, Any], *, seconds: float = 600) -> dict[str, Any]:
        """Play one ordinary game at normal speed, with real key presses."""

        if not self.live:
            raise RuntimeError("Open the game with ChromeDino(live=True) to watch it")
        return self.call(
            0, "options => flashrl.watch(options)", {"spec": policy, "seconds": seconds}
        )

    def close(self) -> None:
        if self._loop.is_closed():
            return
        if self._browser is not None:
            self._run(self._browser.close())
        if self._playwright is not None:
            self._run(self._playwright.stop())
        self._loop.close()

    def __enter__(self) -> ChromeDino:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def training_stream_seed(seed: int, page: int) -> int:
    """Keep training games far away from the small seeds used for selection and evaluation."""

    return 1_000_000_000 + seed * 10_000_000 + page * 1_000_000


class ChromeDinoEnv(gym.Env):
    """Gymnasium interface to one real game. Convenient, but slower than ``ChromeDino.rollout``."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": FRAMES_PER_SECOND // FRAME_SKIP}

    def __init__(
        self,
        render_mode: str | None = None,
        max_frames: int = TEN_MINUTES,
        frame_skip: int = FRAME_SKIP,
    ) -> None:
        self.render_mode = render_mode
        self.max_frames = max_frames
        self.frame_skip = frame_skip
        self.observation_space = spaces.Box(-2.0, 2.0, (OBS_SIZE,), np.float32)
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self.browser = ChromeDino()
        if render_mode == "rgb_array":
            self.browser.call(0, "() => flashrl.setDrawing(true)")

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        game_seed = seed if seed is not None else int(self.np_random.integers(2**31))
        # options may hold "speed" and "skipIntro", the training-only starts that rollout() uses.
        obs = self.browser.call(
            0, "([seed, start]) => flashrl.reset(seed, start)", [game_seed, options or {}]
        )
        return np.array(obs, dtype=np.float32), {"game_seed": game_seed}

    def step(self, action: int):
        result = self.browser.call(
            0, "([action, skip]) => flashrl.step(action, skip)", [int(action), self.frame_skip]
        )
        terminated = bool(result["crashed"])
        truncated = not terminated and result["frames"] >= self.max_frames
        reward = DEFAULT_REWARD["crash" if terminated else "alive"]
        info = {name: result[name] for name in ("score", "frames", "cleared", "killer")}
        return np.array(result["obs"], dtype=np.float32), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        from io import BytesIO

        from PIL import Image

        data = self.browser.call(0, "() => flashrl.screenshot()").split(",", 1)[1]
        return np.asarray(Image.open(BytesIO(base64.b64decode(data))).convert("RGB"))

    def close(self) -> None:
        self.browser.close()
