"""The errors of a BNO08x sensor hub (CEVA's SH-2 firmware on the BNO080/085/086).

CEVA's datasheet (BNO08X 1000-3927 v1.17, figure 6-14) states the fusion's, simulated over 210 devices. They are the
gaming rotation vector's here, which uses no magnetometer. For noise it defers to Bosch's BMF055 (gyroscope 0.014°/s/√Hz,
accelerometer 150 µg/√Hz, no bias stability). The figures marked assumed are RTB's, within those.
"""

from __future__ import annotations

import math

DEG = math.pi / 180.0
DRIFT = 0.5 * DEG / 60  # rad/s, its heading's (stated)
TILT = 1.5 * DEG / math.sqrt(2)  # rad, on each of two axes: its static non-heading error (stated)
GYRO_NOISE = 0.1 * DEG  # rad/s, white, each report (assumed)
GYRO_OFFSET = 0.1 * DEG  # rad/s, sd of an axis's offset after the hub's dynamic calibration (assumed)
ACCEL_NOISE = 0.04  # m/s², white, each report (assumed: about one LSB of a 12-bit part at ±8 g)
ACCEL_OFFSET = 0.1  # m/s², sd of each axis's offset (assumed)
