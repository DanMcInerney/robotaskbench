# firmware/crazyflie: the Crazyflie 2.1+ firmware in the loop

Bitcraze's crazyflie-firmware, release 2026.08, runs unmodified as a native 32-bit program. RTB emulates only what lies
below the STM32F405's peripherals. Everything here is GPL-3.0-or-later ([COPYING](COPYING)); [NOTICE](NOTICE) lists what the
built programs contain.

One change to how it behaves, a stated deviation since 28 November 2026, because the lock interferes with testing: a
flying drone whose setpoint is 2 s old hovers where it is, where 2026.08's supervisor stops the motors and locks it
until a reboot. Bitcraze's checkout stays clean and its `commander.c` is compiled as it is, with one function renamed
(`tools/fileset.py`'s `RENAMED`), which [deviation/hover.c](deviation/hover.c) wraps. That file says exactly what it
renews and what it leaves as it was. The firmware still reports its tag, so this file and the kit
(`rtb/kits/crazyflie.py`) are where the change is stated.

## Layout

| Path | What it is |
|---|---|
| `build.sh` | The builder stage's seven steps: the ARM reference build, the drone's libm for the hosts, both host builds with the proof that their math is that libm and the check that FreeRTOS's heap is aligned as on the drone, libm's contract test, the constants check, the tables (they must be equal), and the source tarball. Run by `docker/world.Dockerfile`'s `crazyflie-firmware` stage. |
| `../common/` | RTB's files every firmware program shares, with no Crazyflie header in them: the simulated clock (`rtb_clock.{h,c}`), the per-tick transport (`rtb_transport.{h,c}`) and the fatal hook both call (`rtb_fatal.h`, which the program defines). The next firmware in the loop (the TurtleBot3's OpenCR) builds them as they are. |
| `include/` | RTB's own STM32F405 and Cortex-M4 headers, in place of ST's and ARM's. `include/win32/` holds two shims for Bitcraze's objects in the Windows build. |
| `rtb.ld`, `rtb-pe.ld` | The host link scripts (ELF and PE). They place the firmware's tables, give the linker symbols Bitcraze's code reads, and align FreeRTOS's heap at 8 as the drone's lies. The ELF one also keeps RTB's code and the C library's apart from the firmware's, which is how a fault's owner is told. |
| `bsp/` | The process frame (the STM32's program, or the nRF51 alone while the STM32 is unpowered), the hard fault a bad access in the firmware's code raises (`faults.c`, Linux), the peripheral library and models, TIM7's microseconds on the clock (`usec_time.c`), the exchange with the world, and the replaced drivers. |
| `port/` | The FreeRTOS port: the lockstep scheduler (one task at a time, each a Windows fiber or a POSIX ucontext) and the Cortex-M4's interrupt rules (PRIMASK, BASEPRI, priorities, nesting, PendSV's deferred yield). |
| `chips/` | The chip models, one file per part, at register level for 2026.08's unmodified drivers; `chips.c` is the board. |
| `deviation/` | RTB's one change to the firmware's behaviour: `hover.c`, a flying drone's setpoint renewed once it is 2 s old (a hover where it is, or a stop left a stop), around Bitcraze's `commanderGetSetpoint`. |
| `libm/` | The drone's libm in the host programs (D3): `host.c` (newlib's `__errno` and the FMA3 check), `rtb_mingw_math.h` (keeps the Windows build's `expf` and `powf` calls), and the contract test's program, `check.c`, with its Cortex-M4 frame for QEMU (`m4.c`, `m4.ld`). |
| `tools/` | The build's Python (standard library only): `objlist.py` (Kbuild's object list), `fileset.py` (what is kept, replaced, left out and added), `hostbuild.py`, `toc.py` (the tables), `surface.py` and `layoutparity.py` (ABI checks), `libm.py` (newlib's libm for the hosts, and the proof), `libmcheck.py` (libm's contract test), `constcheck.py` (RTB's `#define` constants against ST's, Arm's and FreeRTOS's) and `heapalign.py` (FreeRTOS's heap at the ARM build's alignment in each host build). |

## Interfaces

These headers are the contracts between owners. Each one documents itself.

| Header | Between | What crosses it |
|---|---|---|
| `bsp/exchange.h` | (a), (b) and (c) | GO/DONE once per 1 ms tick, in shared memory with two wake-ups: a memfd plus eventfds on Linux, named objects on Windows. Also the persist area, the end statuses and the world's STOP. |
| `../common/rtb_transport.h` | (a) and (c) | The transport alone, with no Crazyflie record in it: the region, the two wake-ups and the sequence handshake, for the next firmware in the loop to reuse. |
| `../common/rtb_clock.h` | (a) and (b) | The simulated clock in ns, and one-shot events delivered as a named interrupt line; the three hooks the program's port gives it. |
| `../common/rtb_fatal.h` | (a) | RTB-side failure (`rtb_fatal`, exit 2), which the common files call and the program defines. |
| `port/rtb_port.h` | (a) | Interrupt raise and delivery, nesting, the masking state, `SCB->ICSR`'s `VECTACTIVE`, `wfi`, where the Crazyflie's clock moves (its four points, a `usecTimestamp` read's 250 ns), and the loops of an STM32 that runs nothing (the nRF51-alone program, a fault). |
| `chips/rtb_bus.h` | (a) and (b) | The I2C buses (multi-drop: wired-OR ACK, wired-AND reads), SPI1 with a chip select on GPIO, and the syslink UART to the nRF51. Also each bus's transfer time. |
| `bsp/rtb_gpio.h` | (a) and (b) | The pin table, chip-driven input pins, and EXTI edges. |
| `chips/rtb_chips.h` | (a) and (b) | The board's power-on (the always-powered parts, and the nRF51 saying whether the STM32 runs and how it starts), the STM32's rail, the per-tick readings and faults, and saving at the end. |
| `bsp/rtb.h` | (a) | Fixed memory: the system memory page, the ITM sink and the CCM reserve. Also RTB-side failure. |

## Ownership

**(a) The port, the clock, interrupts and the replaced drivers:**

- `port/`, `../common/` (the clock, the transport, the fatal hook), `bsp/usec_time.c`, `bsp/core.c` (NVIC, SCB,
  SysTick), `bsp/vectors.c`;
- `bsp/main.c`, `bsp/faults.c`, `bsp/exchange.c`, `bsp/gpio.c`, `bsp/bus.c`, `bsp/stdperiph.c`;
- the replaced drivers `bsp/i2c_drv.c`, `deck_spi.c`, `uart_syslink.c`, `nvic.c`, `usb.c` and `bootloader.c`;
- `include/`, the link scripts, `tools/` and `build.sh`.

The port runs the scheduler in lockstep. Its delivery points, the order of a tick boundary and the clock's four
moving points are in `rtb_port.h`. The replaced drivers enable their interrupt lines at the real drivers' priorities
(`nvicconf.h`), so the ARM port's priority checks pass as on the drone. TIM7 counts as 2026.08 programs it, 1.2 %
slow (`bsp/usec_time.c`).

**(b) The chips:**

- `chips/`, one file per part: BMI088, BMP3xx, six VL53L1x, PCA9534, PMW3901, the 24AA64 EEPROM and the nRF51;
- `chips/rtb_chips.h`.

`chips/chips.c` is the board. It powers every part on in a fixed order, wires the Multi-ranger's XSHUT lines to the
PCA9534, checks GO's readings once, and gives each chip its share of a tick. `chips/models.h` lists what each part
offers the board, and `chips/regchip.c` serves the I2C chips that are files of registers. Each file says what it
models, from the datasheet or the driver, and marks every other figure (assumed) or (unconfirmed).

| File | Part | Where |
|---|---|---|
| `bmi088.c` | BMI088 gyro and accelerometer: GO's sample each tick, data ready on INT3, the Bosch gyro self-test; GO's INT3 fault (the line chattering) | I2C3 0x69 and 0x18 |
| `bmp3xx.c` | BMP388: trim, conversions at the ODR the driver sets, encoded by inverting bmp3.c's float compensation | I2C3 0x77 |
| `eeprom_24aa64.c` | 24AA64: 32-byte pages, the 5 ms write cycle, ACK polls that start no cycle, contents in the persist area | I2C1 0x50 |
| `pca9534.c` | PCA9534: the Multi-ranger's five XSHUT lines | I2C1 0x20 |
| `vl53l1x.c` | Six VL53L1x: address moves, XSHUT, durations derived from what ST's API programs, ranges from GO through DONE's due mask | I2C1, 0x29 at power-on |
| `pmw3901.c` | PMW3901: its IDs and init, motion bursts from GO's counts | SPI1 mode 0, CS on PB4 |
| `ds28e05.c` | The two decks' 1-wire memories, in Bitcraze's deck info format, Flow v2 found first | the nRF51's 1-wire bus |
| `nrf51.c` | The nRF51 as nRF firmware 36f2845 runs: syslink, ESB with safelink, power reports, the 1-wire scan and refused writes, bootloader commands, the deck controller's DFU power cycle, and pm.c's state machine, which powers the STM32 on and off, with RTB's hold on it after starts that fail. It runs on while the STM32 resets or is unpowered, and its pending deadlines persist. | the syslink UART; ESB; the STM32's supply and reset |

On the bench every part is found, the self-test passes, and the drone is ready to fly by T_boot (`T_BOOT_S` in
`rtb/kits/crazyflie_firmware.py`, with the boot's measured marks).

**(c) The Python side:**

- `rtb/hosts/firmware.py`: any firmware in the loop as a child process: the transport
  (`firmware/common/rtb_transport.h`'s mirror), `Record` (a C struct's Python mirror), the wall guard, restarts and the
  tick log.
- `rtb/kits/crazyflie_build.py`: the build's key, its export into the cache, this platform's program and its tables.
- `rtb/kits/crazyflie_firmware.py`: the Python mirror of `bsp/exchange.h`, the board, `fw.log` (GO, the outputs and
  the faults), both replays and T_boot.
- `rtb/kits/crazyflie_drone.py`: one drone's tick, composed once for the bench and the kit: readings, the board, the
  radio and the link's client, the motors and the battery. Physics stays the world's.
- `rtb/kits/crazyflie_crtp.py` (RTB's CRTP client), `crazyflie_radio.py` (the world's Crazyradio, polling as cflib
  does), `crazyflie_plant.py` (the motors, the battery and each tick's readings, from `crazyflie_sensing.py`'s models,
  shared with the kit) and `crazyflie_bench.py` (the bench, in a minimal MuJoCo world: at rest, never stepped, or
  flying; and `record` and `replay`, the firmware across platforms).
- `tests/c_header.py`: a C header as C sees it, and a set of `Record`s checked against it, for any firmware's
  contract tests.

`exchange.h` is (c)'s contract with (a) and (b). A layout change goes in one commit on both sides, with a version bump.

**(d) The drone's libm and the constants check:**

- `libm/`, `tools/libm.py`, `tools/libmcheck.py`, `tools/constcheck.py`;
- their steps in `build.sh` (2, 4, 5, and newlib's files in the source tarball), `hostbuild.py`'s `--libm`, the
  Windows build's `math` include and the two math flags in `HOST_FLAGS`.

Both programs link newlib's libm, built from the source of the newlib that Bitcraze's ARM build links, with the
drone's fused multiply-adds (x86 FMA3). Its 17 functions and `sincosf`, which the hosts' GCC makes of `sinf` and
`cosf`, must match the drone's libm on QEMU's Cortex-M4 bit for bit. A function
the firmware starts calling fails `libm/check.c`'s compile until it has a `SPEC_` line. A call the hosts' compiler
makes and the drone's doesn't fails the proof until it is handled.

## Building

- **World image:** it builds the Linux program in its `crazyflie-firmware` stage. The image's
  `/opt/rtb/crazyflie/` holds `cf2-rtb`, `toc.json`, `source.tar.gz`, `COPYING` and `NOTICE`. QEMU, which runs libm's
  contract test, stays in the stage.
- **The hosts need x86 FMA3:** Intel since Haswell, AMD since Piledriver (assumed). Without it the programs stop
  before `main` with exit code 2 and a line on stderr.
- **Local Windows episodes:** `uv run python -m rtb assets --only crazyflie-firmware` exports the Windows program into
  `assets/cache/crazyflie-firmware/<key>/`. It needs Docker, and takes about two minutes the first time. The key
  hashes the Dockerfile's stage and every file here.
- **Tests:** `tests/test_crazyflie_firmware.py` uses that directory's build (`cf2-rtb` on Linux, which the export
  carries too, `cf2-rtb.exe` on Windows). Its four contracts compare the tables with the ARM build's, the Python
  mirrors with `exchange.h` and `rtb_transport.h`, and libm with the drone's results (`libm-check` or
  `libm-check.exe` against `libm-arm.json`). The rest run the program on its own and on the bench: boot by T_boot,
  determinism and both replays, hover on 16 seeds, a roll step, faults, and the chips. A test that needs the build
  makes it first when the cache does not have it (Docker, once per key), in every tier: one that cannot be made fails
  those tests, and none skips. The tests' engine marker is `mujoco`.
- **Across platforms:** `python -m rtb.kits.crazyflie_bench record DIR` on one, `replay DIR` on the other (the design's
  §5 has the two commands, for Windows and the world image).

## Probing

To probe without the image, use a container with the stage's packages, a checkout at the tag and an ARM build in
`FW/build`, and newlib's source unpacked from `/usr/src/newlib/` as NEWLIB. Then:

    python3 tools/libm.py build --map FW/build/cf2.map --newlib NEWLIB --rtb . --target linux|windows --out LIBM
    python3 tools/hostbuild.py --fw FW --rtb . --target linux|windows --out OUT --libm LIBM/libnewlibm.a \
        [--audit] [--debug-info]
    python3 tools/libm.py proof --map FW/build/cf2.map --archive LIBM/libnewlibm.a --target T --exe OUT/cf2-rtb[.exe]
    python3 tools/libmcheck.py build|qemu|compare|digest ...                # see its docstring, or build.sh step 4
    python3 tools/constcheck.py --fw FW --rtb .
    python3 tools/toc.py BINARY --build NAME > toc.json;  python3 tools/toc.py --equal A.json B.json ...
    python3 tools/layoutparity.py FW/build/cf2.elf OUT/cf2-rtb      # OUT built with --debug-info
    python3 tools/surface.py FW/build OBJECTS_JSON                   # objects.json from tools/objlist.py

A program started with no exchange arguments runs on its own: `cf2-rtb [--drone N] [--ticks N]`. GO stays all zero.
With `--ticks N` it stops at tick boundary N (N ms of simulated time) with exit code 0 and prints one line on stdout:
`cf2-rtb stopped at tick N: done-hash H, S task switches`, where H hashes every DONE record. Two runs print the same
line, on Linux and on Windows. A firmware end (an assert, the watchdog, a reset, the bootloader) prints `cf2-rtb ended
at tick N with status S: ...` and exits with `40 + S`. RTB's own failures exit with 2 and a line on stderr.

For a faster loop than the image, keep one such container running with this directory and the checkout mounted, and
rebuild only the host programs with `hostbuild.py` (about 10 s for one target at `-j 12`). `--debug-info` keeps
symbols for gdb, which the container's `gdb` runs as it is (`break rtb_fatal` finds RTB's own stops).
