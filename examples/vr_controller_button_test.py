#!/usr/bin/env python3
"""
Test VR **left thumbstick** (recording shortcuts) on the live XLeVR stream while connected
to the robot. Does not call teleop.get_action() or robot.send_action(), so moving the
controllers does not command the arms.

Example:
  cd /path/to/lerobot && PYTHONPATH=src python examples/vr_controller_button_test.py \\
    --robot.type=xlerobot_2wheels \\
    --robot.id=my_xlerobot_2wheels_lab \\
    --teleop.type=xlerobot_vr

Press Ctrl+C to exit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from lerobot.configs import parser
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.teleoperators import TeleoperatorConfig, make_teleoperator_from_config
from lerobot.teleoperators.xlerobot_vr.xlerobot_vr import XLerobotVRTeleop
from lerobot.utils.utils import init_logging
import logging

logger = logging.getLogger(__name__)

THRESHOLD = 0.7

# Matches VREventHandler._process_left_controller (edge + held directions).
DIRECTION_HELP = (
    ("thumbstick right (X+)", "Exit loop early"),
    ("thumbstick left (X-)", "Re-record / delete episode"),
    ("thumbstick up (Y+)", "Stop recording"),
    ("thumbstick down (Y-)", "Reset robot position"),
)


def _thumb(meta: dict) -> tuple[float, float]:
    t = (meta or {}).get("thumbstick") or {}
    return float(t.get("x", 0) or 0), float(t.get("y", 0) or 0)


@dataclass
class VrButtonTestConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig

    def __post_init__(self) -> None:
        if self.teleop.type != "xlerobot_vr":
            raise ValueError("Use --teleop.type=xlerobot_vr for this script.")


@parser.wrap()
def main(cfg: VrButtonTestConfig) -> None:
    init_logging()
    logger.info("VR left-thumbstick test — arms will not be commanded (no get_action / send_action).")
    logger.info("Recording mapping (threshold ±%.1f, same as VREventHandler):", THRESHOLD)
    for direction, action in DIRECTION_HELP:
        logger.info("  %s → %s", direction, action)

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop)
    if not isinstance(teleop, XLerobotVRTeleop):
        raise TypeError("Expected XLerobotVRTeleop instance.")

    robot.connect()
    teleop.connect(robot=robot)

    monitor = teleop.vr_monitor
    prev_x, prev_y = 0.0, 0.0
    last_status_t = 0.0
    status_interval_s = 2.0

    logger.info("Streaming… Open XLeVR in the headset; move the **left** thumbstick. Ctrl+C to quit.")

    try:
        while True:
            t = time.perf_counter()
            dual = monitor.get_latest_goal_nowait() if monitor else None
            left_meta = {}
            if dual:
                lg = dual.get("left")
                left_meta = getattr(lg, "metadata", None) or {}

            tx, ty = _thumb(left_meta)

            if tx != prev_x or ty != prev_y:
                logger.info("RAW left thumbstick  x=%.3f  y=%.3f", tx, ty)

            if tx > THRESHOLD and prev_x <= THRESHOLD:
                logger.info("EDGE → Exit loop early (thumbstick right)")
            if tx < -THRESHOLD and prev_x >= -THRESHOLD:
                logger.info("EDGE → Re-record episode (thumbstick left)")
            if ty > THRESHOLD and prev_y <= THRESHOLD:
                logger.info("EDGE → Stop recording (thumbstick up)")
            if ty < -THRESHOLD and prev_y >= -THRESHOLD:
                logger.info("EDGE → Reset robot position (thumbstick down)")

            prev_x, prev_y = tx, ty

            if t - last_status_t >= status_interval_s:
                last_status_t = t
                logger.info("— heartbeat — thumbstick x=%.3f y=%.3f", tx, ty)

            time.sleep(1 / 60)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        teleop.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
