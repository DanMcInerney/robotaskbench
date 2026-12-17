# firmware/opencr: the TurtleBot3 Burger's OpenCR firmware in the loop

ROBOTIS's OpenCR board package 1.5.2 with Dynamixel2Arduino 0.6.2, unmodified (the sketch ROBOTIS flashes on a ROS 2
Burger), built for the PC as a static 32-bit Linux program, `opencr-rtb`, which the world steps in lockstep with the
simulation.

## Layout

| Path | What |
| --- | --- |
| `build.sh` | the build stage's script: the ARM reference build, the pin, the host build, the surface, the layouts |
| `tools/` | `sketch.py` and `armbuild.py` (the Arduino builder's rules and recipes), `pin.py`, `fileset.py` (what is kept, replaced, left out), `hostbuild.py`, `surface.py` |
| `abi/` | newlib's type identities (`stdint.h`), its other declarations (`newlib.h`), and their check (`check.cpp`) |
| `bsp/exchange.h`, `exchange.c` | the OpenCR's records with the world: GO and DONE, turns of kind TICK, WAIT and RESUME, with the DYNAMIXEL bus's and the USB link's bytes |
| `port/` | the board below ST's HAL: boot, the NVIC and the clock's points (`core.c`, `rtb_port.h`), the vectors, the DMA, UART, SPI, ADC, timer, GPIO, flash, RTC and RCC models, the USB CDC device (`usb_cdc.c`), ITCM RAM (`itcm.c`), `drv_micros.c` and `system_clock.c` |
| `chips/icm20648.c` | the IMU on SPI1, with its low-pass filters and data rate |
| `NOTICE`, `COPYING` | the program's licences (GPL-3.0; each part's notice) |

`firmware/common/` (the transport and the event clock) is shared with the Crazyflie and unchanged.

## Interfaces

- **The world's side** is `rtb/kits/turtlebot3_firmware.py`: the exchange's mirror, `burger()` (the wheels' bus), the
  `Board` (its WAITs fed to `rtb/kits/dynamixel.py`'s `DynamixelBus`), the tick log and `FirmwareReplay`. The process
  and its turns are `rtb/hosts/firmware.py`'s (`Layout.turn_kind`, `tick(on_wait=...)`).
- **The build** is `rtb/kits/turtlebot3_build.py`, an instance of `rtb/kits/firmware_build.py`'s `FirmwareBuild`
  (the one owner of every firmware build's key, cache and Docker build, the Crazyflie's too): `key()`, `build()`
  (docker/world.Dockerfile's `opencr-firmware-out` stage into assets/cache/opencr-firmware/<key>/), and `linux()`,
  which runs Python where the program runs (here on Linux; in the stage's image on Windows: there is no Windows
  build). The build's `report.json` records the compilers, the effective flags and the ARM image's fused
  multiply-adds.
- **The tests** are tests/test_turtlebot3_firmware.py, the bench `rtb/kits/turtlebot3_bench.py`.

## Running and probing

    uv run python -c "from rtb.kits import turtlebot3_build as b; print(b.linux(['rtb.kits.turtlebot3_firmware', 'run', '--seconds', '12']).stdout)"
    opencr-rtb --ticks 9500 [--trace]     # standalone, in the stage's image: no world, every WAIT answered with nothing

The run's end prints one line, attached or alone: the tick, the turns, the WAITs, the ITCM accesses and the IMU's
WHO_AM_I and data reads (the Board's record keeps it as `end`). `--trace` logs every WAIT's bytes to stderr. Under
gdb (the program has `-g`), `handle SIGSEGV nostop noprint pass` first: ITCM accesses at address 0 are SIGSEGVs the
port performs (port/itcm.c).
