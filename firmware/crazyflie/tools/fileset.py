"""Which of the ARM reference build's objects the host build compiles as they are, which it replaces with RTB's file
of the same API, and which it leaves out. One table, read by the host
build (hostbuild.py) and by the surface report (surface.py).

Paths are relative to the firmware checkout (Bitcraze's) or to firmware/crazyflie/ (RTB's)."""

# Bitcraze files that program STM32 registers directly or hold Cortex-M asm, and the FreeRTOS Cortex-M port: RTB's
# file takes the left-out file's place in the link order, with its header and API (and its parameters: usec_time.c's
# `usec.reset`). exti.c is not among them, unlike the design's first table: it calls only ST's library (NVIC_Init,
# EXTI_GetITStatus, ...), so it stays Bitcraze's, its weak EXTIx_Callback defaults included (B0).
REPLACED = {
    "src/drivers/src/i2c_drv.c": "bsp/i2c_drv.c",
    "src/deck/api/deck_spi.c": "bsp/deck_spi.c",
    "src/drivers/src/uart_syslink.c": "bsp/uart_syslink.c",
    "src/hal/src/usec_time.c": "bsp/usec_time.c",
    "src/drivers/src/nvic.c": "bsp/nvic.c",
    "src/hal/src/usb.c": "bsp/usb.c",
    "src/modules/src/bootloader.c": "bsp/bootloader.c",
    "vendor/FreeRTOS/portable/GCC/ARM_CM4F/port.c": "port/port.c",
}

# Left out with nothing of the same name in their place: ST's and ARM's code for the chip itself.
LEFT_OUT = {
    "src/hal/src/usb_bsp.c": "ST USB OTG board support (src/hal/src/Kbuild:19-20); usb.c's cable is never plugged in",
    "src/hal/src/usbd_desc.c": "ST USB device descriptors, on ST's USB headers; usb.c's cable is never plugged in",
    "src/init/startup_stm32f40xx.S": "the Cortex-M vector table and reset handler; bsp/main.c is the host's entry",
    "src/lib/CMSIS/STM32F4xx/Source/system_stm32f4xx.c": "ST's clock tree set-up; bsp/stdperiph.c",
}
LEFT_OUT_DIRS = {
    "src/lib/STM32F4xx_StdPeriph_Driver/": "ST's peripheral library; bsp/stdperiph.c and include/ (decision 2)",
    "src/lib/STM32_USB_Device_Library/": "ST's USB device library; usb.c's cable is never plugged in",
    "src/lib/STM32_USB_OTG_Driver/": "ST's USB OTG driver; usb.c's cable is never plugged in",
}

# Kept, compiled with their symbols renamed so that they do not take the host C library's place: the firmware's
# malloc/free (for C++ apps; no C code in the object set calls them) would replace glibc's and MinGW's allocator for
# the C library's own allocations, and its abort is a bare `while (1)`. Bitcraze's main is called by RTB's. And
# commander.c's commanderGetSetpoint, which RTB's deviation/hover.c wraps: RTB's one change to how the firmware
# behaves, a stated deviation (a drone whose setpoint is 2 s old hovers, where 2026.08 locks it; the file says why).
#
# COUNTED files keep their names but have loops whose length a client sets, with nothing in them that moves the
# simulated clock: the two capAngle()s, whose angle is a setpoint's (one of 2^32 degrees or more, or infinite, never
# wraps), and the collision avoidance's projection (colAv.vorIters passes). GCC calls the port at each of their basic
# blocks, which takes a long loop's time (port/rtb_port.h, "The clock"); the code it generates computes the same.
#
# And RTB's replacements, linked in among Bitcraze's objects, are compiled without a section per function, so that
# rtb.ld can put their code with the rest of RTB's: their whole `.text` (Bitcraze's files have `.text.<function>`).
COUNTED = ["-fsanitize-coverage=trace-pc"]
ONE_TEXT = ["-fno-function-sections"]
RENAMED = {
    **{src: ONE_TEXT for src in REPLACED},
    "src/utils/src/malloc.c": ["-Dmalloc=bitcraze_malloc", "-Dfree=bitcraze_free"],
    "src/utils/src/abort.c": ["-Dabort=bitcraze_abort"],
    "src/init/main.c": ["-Dmain=bitcraze_main"],
    "src/modules/src/commander.c": ["-DcommanderGetSetpoint=bitcraze_commanderGetSetpoint"],
    "src/modules/src/controller/controller_pid.c": COUNTED,
    "src/modules/src/controller/controller_indi.c": COUNTED,
    "src/modules/src/collision_avoidance.c": COUNTED,
}

# RTB's own files with no counterpart in the ARM build, linked after Bitcraze's objects.
ADDED = [
    "bsp/main.c",
    "bsp/vectors.c",
    "bsp/stdperiph.c",
    "bsp/core.c",
    "bsp/faults.c",
    "bsp/gpio.c",
    "bsp/exchange.c",
    "bsp/bus.c",
    "port/rtb_wfi.c",
    "chips/chips.c",
    "chips/regchip.c",
    "chips/bmi088.c",
    "chips/bmp3xx.c",
    "chips/eeprom_24aa64.c",
    "chips/pca9534.c",
    "chips/vl53l1x.c",
    "chips/pmw3901.c",
    "chips/ds28e05.c",
    "chips/nrf51.c",
    "chips/launcher.c",
    "deviation/hover.c",
]

# RTB's files shared by every robot's firmware program (firmware/common/, beside this robot's directory: COMMON_DIR,
# from it), linked after ADDED: the lockstep clock and the transport. Their directory is on the include path of RTB's
# own files, after this robot's.
COMMON_DIR = "../common"
COMMON = [
    "rtb_clock.c",
    "rtb_transport.c",
]

# Header directories of ST's and ARM's that leave the include path with the files above. RTB's include/ provides
# every name kept code includes from them; port/ provides FreeRTOS's portmacro.h.
DROPPED_INCLUDES = [
    "vendor/CMSIS/CMSIS/Core/Include",
    "vendor/FreeRTOS/portable/GCC/ARM_CM4F",
    "src/lib/CMSIS/STM32F4xx/Include",
    "src/lib/STM32_USB_Device_Library/Core/inc",
    "src/lib/STM32_USB_OTG_Driver/inc",
    "src/lib/STM32F4xx_StdPeriph_Driver/inc",
]

# ST files elsewhere on the include path, which RTB's include/ shadows (it comes first). The host build asserts that
# no compile read any of them, nor anything under DROPPED_INCLUDES.
ST_FILES_ON_PATH = ["src/config/stm32f4xx_conf.h"]


# Symbols kept code references only from sections the ARM link's --gc-sections drops, and which nothing defines: ELF's
# ld (ARM and Linux) never resolves them. MinGW's ld wants a definition even for sections it drops, so the Windows
# link points each at bsp/main.c's rtb_unlinked, which ends the process as an RTB fault if ever reached (B0).
PE_UNLINKED = {
    "arm_cfft_init_f32": "arm_rfft_fast_init_f32.c's FFT set-up; the CMSIS-DSP file defining it is not in Kbuild's set",
    "sensorsBmi088_SPI_deviceInit": "the Bolt's SPI-connected BMI088 (sensors_bmi088_bmp3xx.c); not built for the CF2",
}


def disposition(src: str) -> tuple[str, str]:
    """('kept' | 'replaced' | 'left out', detail) for a source path relative to the firmware checkout."""
    if src in REPLACED:
        return "replaced", REPLACED[src]
    if src in LEFT_OUT:
        return "left out", LEFT_OUT[src]
    for d, why in LEFT_OUT_DIRS.items():
        if src.startswith(d):
            return "left out", why
    return "kept", ""
