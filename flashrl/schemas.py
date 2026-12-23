"""Stable identity constants for FlashRL artifacts."""

ENVIRONMENT_ID = "chrome://dino"
ENVIRONMENT_VERSION = 3
OBSERVATION_SCHEMA_VERSION = 3
ACTION_SCHEMA_VERSION = 3
REWARD_SCHEMA_VERSION = 3

OBSERVATION_NAMES = (
    "height",
    "vertical_velocity",
    "jumping",
    "ducking",
    "speed",
    "first_gap",
    "first_width",
    "first_height",
    "first_y",
    "second_gap",
    "second_width",
    "second_height",
    "second_y",
)
ACTION_NAMES = ("RUN", "JUMP", "DUCK")
