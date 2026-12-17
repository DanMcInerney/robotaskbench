/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The nRF51822 at the syslink UART: Bitcraze's
 * crazyflie2-nrf-firmware at 36f2845 as its Makefile builds it for a Crazyflie 2.1 (platform cf2, BLE=1; neither
 * RSSI_ACK_PACKET variant, no PM_SYSLINK_INCLUDE_TEMP), at its three ends: syslink frames to and from the STM32
 * (chips/rtb_bus.h), ESB packets to and from the world's Crazyradio (exchange.h's GO uplink and DONE ACK), and the
 * STM32's supply and reset line (rtb_chips.h). File names below are that source's.
 *
 * Time. The nRF51 counts milliseconds from its own power-on (systick.c), on a clock of its own that runs on while the
 * STM32 resets or is unpowered and the program restarts: `epoch_ns` is the nRF's time at this program's t = 0, and a
 * program that ends hands the next one, which starts at the next tick boundary, its clock. Its millisecond falls on
 * the STM32's (assumed): every switch below happens at a tick boundary, so the clock stays on whole milliseconds. Its
 * main loop starts at its 250th ms (assumed: main.c's 100 ms boot delay, memory.c's two 10 ms delays, the 1-wire scan
 * and BLE's start), which matters only to the radio gate's 3 s timeout. Its main loop takes no time (declared): a
 * frame from the STM32 is handled as its last byte arrives, replies start at once, and a tick boundary is a pass of
 * the loop, after the radio has taken the tick's uplink (the radio's interrupt answers it whatever the pass does).
 *
 * Power (pm.c pmProcess, the state machine AllOff, SysOff, SysPowered, SysBootSetup, SysRunning; main.c). Each pass
 * steps it at most once, when more than its delay has passed since the last step or idle refresh (2 ms; 350 ms to
 * leave SysOff upwards), and the pass refreshes that time whenever the delay has passed, with or without a step, as
 * pmProcess does. Up: SysPowered switches the STM32's supply on with its reset held (pmPowerSystem), SysBootSetup sets
 * BOOT0 and starts the UART (pmSysBoot), SysRunning releases the reset (pmRunSystem): the STM32 starts. Down, the same
 * in reverse, and from SysOff the nRF's own system off (pmNrfPower). So:
 * - the STM32 runs exactly while the state is SysRunning and no hold (below) is on. A program is either the STM32's
 *   (it ran from the program's power-on) or the nRF51 alone (rtb_chips.h's RTB_STM32_OFF: no firmware, DONE's power
 *   clear). A step out of SysRunning ends the STM32's program, and a step into it the nRF51 alone's, both with
 *   RTB_STATUS_POWER: the next program is the other kind (during a hold neither step does). The STM32 starts at the
 *   next tick boundary after the nRF releases its reset (up to 1 ms late). The STM32 comes up from a power-on (its RAM
 *   lost, PORRST) if its supply went off since it last ran, else from what ended its last run: its own reset, or, if
 *   the nRF stopped it, a pin reset (held in SysBootSetup or SysPowered and released, its supply on throughout).
 * - The episode's first power-on is the STM32's: the nRF powered on 357 ms before, its state machine having left
 *   SysOff at its 351st ms (more than 350 ms after its power-on) and stepped up every 3 ms (more than 2).
 * - ESB bootloader SYSOFF (syslink silenced until the STM32 sends a frame, as syslinkDeactivateUntilPacketReceived)
 *   and syslink PM_ONOFF_STM_OFF set the target SysOff: the STM32 is held in reset at the next step, unpowered two
 *   steps later; the nRF keeps answering the radio. ESB SYSON (BOOT0 low, syslink's parser reset, the forwarding gate
 *   closed for 3 s, as there) sets the target SysRunning: from SysOff the first step waits more than 350 ms from the
 *   last refresh. ESB ALLOFF and syslink PM_ONOFF_SWITCHOFF set the target AllOff: down to SysOff, then the nRF's
 *   system off ends the program with RTB_STATUS_OFF, and the drone is off for the rest of the episode (nothing in
 *   RTB's world presses its button).
 * - Syslink PM_DECKCTRL_DFU, which a client asks for by writing the DeckCtrl DFU memory's command byte whatever decks
 *   are fitted (2026.08's deckctrl_dfu_memory.c), cycles the system's power, the main loop blocked in it throughout
 *   (pm.c pmDeckctrlDfu): down to SysOff a step at a time, 11 ms there (its delay(1) and delay(10)), up to SysRunning
 *   (the first step, as ever, more than 350 ms after the last refresh), and 11 ms more. So the STM32 goes through a
 *   power-on, its RAM lost, some 370 ms after it stopped. WKUP, which tells a DeckCtrl's controller its mode, is read
 *   by nobody: none is fitted. The radio's interrupt answers until its RX queue is full, and the packets in it go to
 *   the main loop when the block ends. The STM32's frames meanwhile (in the 3 ms or so before it is held in reset,
 *   and in its first 11 ms) are taken as they arrive (declared: on the nRF51 they wait in its UART's queue for the
 *   main loop), another PM_DECKCTRL_DFU among them ignored.
 * - The hold (RTB's, not the drone's, and with no source: declared). When the STM32's run ends, however it ends,
 *   before it has told the nRF51 RADIO_READY (which the firmware does only after its self-test, system.c), the STM32
 *   is held in reset from there: HOLD_MIN_NS, doubled with each such run in a row up to HOLD_MAX_NS. A run that told
 *   it RADIO_READY starts the count again, as does the nRF51's own reset. On the drone the STM32 starts again at
 *   once. A program is costly to start in wall time and a client can end one every few ms (a polled firmware asserts
 *   9 ms into each boot; SYSOFF and SYSON in turn), so without it a client could slow its world as much as it liked;
 *   doubling bounds the starts in any stretch of simulated time, whatever the machine. The hold is over the nRF's
 *   clock, so it depends on nothing but simulated time. While it lasts the nRF51 alone runs as ever (it ACKs, takes
 *   its bootloader's commands and steps its state machine, whose steps out of and into SysRunning end no program, the
 *   STM32 running in neither), and what it would tell the STM32 is lost. The hold's end, in SysRunning, ends the
 *   nRF51 alone's program with RTB_STATUS_RELEASED. The longest is over before cflib's stm_power_cycle (1 s off, then
 *   SysOff's 350 ms) starts the STM32 again, so no hold delays that.
 * - Not modelled: the button, charging, the ADC's own cadence and the temperature (below), and the time the STM32
 *   takes from its supply coming up to running its first instruction (assumed 0, unconfirmed).
 *
 * Syslink (syslink.c; main.c handleSyslinkEvents). Frames are BC CF type len data ckA ckB, parsed byte by byte as the
 * nRF parses them (Fletcher-8 over type, len and data; len over 64 restarts). Nothing is sent until one valid frame
 * has arrived, nor while the STM32 does not run (its UART is off or the STM32 cannot hear it). RADIO_CHANNEL,
 * DATARATE, CONTWAVE, POWER (1 byte) and ADDRESS (5) are applied and echoed; RADIO_READY is answered with an empty
 * RADIO_READY; RADIO_RAW goes to the TX queue (dropped when it is full, or longer than an ESB packet's 32 bytes, as
 * there: syslink_radio.c); RADIO_P2P_BROADCAST turns BLE off and is sent to no one (declared: no other drone hears
 * this one); SYS_NRF_VERSION, DEBUG_PROBE and the OW_* commands are answered; PM_ONOFF_* and PM_DECKCTRL_DFU, above;
 * LED_ON/OFF and SHUTDOWN_ACK change nothing anyone can see; unknown types are ignored, as there.
 *
 * ESB (esb.c esbInterruptHandler and setupTx; main.c mainloop), for the world's unicast uplinks:
 * - The radio receives only once its start gate opens (RADIO_READY, or 3 s after the main loop's first pass, once
 *   per nRF power-on), and only while it sits on the world's link: channel 80, 2 Mbit/s, address E7E7E7E7E7 (assumed:
 *   the world's Crazyradio stays on the drone's default link), with no carrier test (CONTWAVE) running. Otherwise
 *   there is no ACK.
 * - Battery query (F3 FE 04) and safelink (F3 05 x, which resets both packet counters) are answered in the interrupt
 *   with a service packet. Then, with the RX queue full (7 packets waiting for the main loop), the packet is dropped
 *   with no ACK. P2P (F3 8x) and radio commands (F3 03 ..) get an empty ACK and go to the main loop; bootloader
 *   packets (F3 FE ..) get a regular ACK and go to the main loop. Any other 2-byte-or-longer F3 packet is dropped
 *   with an empty ACK. Everything else (the 1-byte FF null included) goes to the main loop, a safelink duplicate
 *   excepted, with a regular ACK, or a resent one for a safelink retry.
 * - A regular ACK first retires the packet sent last, unless that was the 1-byte null ACK (so a service packet retires
 *   a TX packet that was never sent, as setupTx does), then carries a pending service packet, else the TX queue's
 *   head, else the 1-byte F3 null; safelink's bits go into a TX packet's and the null's first byte.
 * - The main loop takes each packet at once (its RX queue stays empty) except while it is blocked (PM_DECKCTRL_DFU,
 *   above; RESET, below). It
 *   forwards what it gets to the STM32 (RADIO_RAW; P2P with its port and RSSI) once RADIO_READY has come or 3 s have
 *   passed since the last SYSON (or the nRF's power-on); radio commands set the channel, rate or power; bootloader
 *   commands, below. Each packet it takes turns BLE off and sets the RSSI the nRF reports to the packet's: 40
 *   (assumed; -40 dBm). Before the first it reports 0, main.c's zero-initialised rssi.
 *
 * Battery (pm.c; main.c sendDataToStmOverSyslink). After PM_BATTERY_AUTOUPDATE, BATTERY_STATE and RADIO_RSSI go every
 * 10 ms, both first due at the nRF's 1010 ms. BATTERY_STATE carries flags 0x04 (pm.c getPowerStatusFlags on a board
 * with a charger: canCharge; on battery, not charging, temperature good, assumed), vBat as the nRF's 10-bit ADC reads
 * the world's battery voltage through its 4.5:1 divider and 1.2 V reference (round(V / 5.4 * 1023), each tick; the
 * ADC's own 12 ms cadence is not modelled), and iSet 0 (assumed: not charging).
 *
 * 1-wire (memory.c, with the decks' DS28E05s of chips/ds28e05.c). At its power-on the nRF scans the bus and caches
 * each memory's ROM ID and first 112 bytes (rebuilt at each program's power-on from the same memories: the same
 * bytes). While BLE is on (until the first ESB packet), SCAN, GETINFO and READ answer from that cache and WRITE fails
 * (-2). After, SCAN answers 10 ms later (memory.c's delay), and GETINFO and READ go to the chips. A WRITE fails (-1)
 * as ds28e05.c's does when the chip gives no verification byte (0xAA) for a segment: 16 ms later, the first segment's
 * wait, or at once for a memory that is not there. Declared: RTB's deck memories are write-protected, so a deck keeps
 * its name, and no boot starts a driver for a deck the drone does not carry. The STM32 takes any answer as its
 * command's success (ow_syslink.c owSyslinkTransfer reads no status), so a client hears that its write went through,
 * as on a drone whose nRF51 failed it, and reads the old bytes back. Neither the bit-banging's own time nor the main
 * loop being blocked in these waits is modelled.
 *
 * Bootloader commands over ESB (main.c handleBootloaderCmd): RESET_INIT queues FF FE FF and the nRF's device address
 * (assumed bytes); RESET, after RESET_INIT, blocks the main loop for 100 ms (msDelay: no forwarding, no battery, no
 * power steps, the STM32's frames waiting in the UART; the radio's interrupt still answers, until its RX queue is
 * full) and then resets the nRF: into its bootloader (data 0: status `bootloader`, the drone off for the episode), or
 * to its firmware, which powers the STM32 off with it (status `power`) and boots afresh: the STM32 unpowered, BLE on,
 * safelink off, the radio gate closed until RADIO_READY or the 3 s timeout, the STM32 powered on at its 357th ms as
 * at the episode's start (the nRF's bootloader time before its firmware runs is assumed 0, unconfirmed). SYSON,
 * SYSOFF and ALLOFF, above; GETVBAT queues FF FE 04 and vBat; STM32_DFU ends the program with status `bootloader`
 * (the STM32's power cycle into its ROM bootloader is not modelled).
 *
 * Every deadline (the RESET, a 1-wire answer, the DFU cycle's waits) and the power state live in the persisted state,
 * so a program that ends leaves them to the next, which takes them up at its power-on.
 *
 * No frame the STM32 can send, and so nothing a client can have it send, ends the program as RTB's failure: rtb_fatal
 * here is for this file's own state being none of its states. */
#include <stdint.h>
#include <string.h>

#include "syslink.h"

#include "models.h"
#include "regchip.h"
#include "rtb.h"
#include "rtb_bus.h"
#include "rtb_clock.h"

#define NRF_BOOT_MS 357u                   /* the nRF's ms count at the STM32's first power-on (pm.c; see Power) */
#define NRF_LOOP_MS 250u                   /* (assumed) mainloop's startupTime (see Time) */
#define STARTUP_DELAY_MS 1000u             /* SYSLINK_STARTUP_DELAY_TIME_MS */
#define SEND_PERIOD_MS 10u                 /* SYSLINK_SEND_PERIOD_MS */
#define RADIO_DISABLED_TIMEOUT_MS 3000u    /* SYSLINK_RADIO_DISABLED_TIMEOUT_MS */
#define OW_SCAN_DELAY_NS (10u * RTB_NS_PER_MS)  /* memory.c owScan's msDelay(10) */
#define OW_WRITE_DELAY_NS (16u * RTB_NS_PER_MS) /* ds28e05.c's msDelay(16) after a segment */
#define DFU_WAIT_NS (11u * RTB_NS_PER_MS)       /* pmDeckctrlDfu's delay(1), its loop's last, and delay(10) */
#define HOLD_MIN_NS (64u * RTB_NS_PER_MS)   /* RTB's (see Power, the hold): the first hold's length, */
#define HOLD_MAX_NS (1024u * RTB_NS_PER_MS) /* and the longest's */
#define RESET_DELAY_NS (100u * RTB_NS_PER_MS)   /* handleBootloaderCmd's msDelay(100) */
#define RSSI_RECEIVED 40u                  /* (assumed) a received packet's RSSISAMPLE */
#define POWER_FLAGS 0x04u                  /* canCharge (assumed: on battery, not charging, temperature good) */
#define VBAT_FACTOR 4.5f                   /* platform.c, CF21: (3/2) / (100 / (100 + 200)) */
/* V_STAG as tools/build/generateVersionHeader.py makes it from git describe: 36f2845 is 5 commits after its tag */
#define NRF_TAG "2026.08 +5"
/* the 4 bytes at flash 0x3FFE0 + 2, the device type string's platform written in production (unconfirmed) */
#define PLATFORM "CF21"
static const uint8_t device_address[6] = {0x5A, 0x3C, 0x9E, 0x71, 0x2B, 0xC4}; /* (assumed) NRF_FICR->DEVICEADDR */

/* The world's Crazyradio link (assumed: the drone's defaults, which the world never changes) */
#define LINK_CHANNEL 80
#define LINK_DATARATE 2 /* esbDatarate2M */
#define LINK_ADDRESS 0xE7E7E7E7E7ull

#define TXQ_LEN 8
#define RXQ_LEN 8 /* esb.c's RX queue: full at RXQ_LEN - 1 packets */
#define OW_MAX_CACHED 4
#define OW_CACHE_ENTRY (8 + 122) /* memory.c's owCache entry: address[8], data[122] */

/* pm.h's PmState and pm.c's statesFunctions delays (ms). The persisted pm_state and pm_target hold its values in ints:
 * the build's -fshort-enums would make the enum one byte, and the persist area's layout is the one the program before
 * left. pm_up and pm_down make every step; the state is only made, not moved, by nrf_boot (SysOff) and by the
 * episode's first power-on, which makes it SysRunning (see Power). pm_process compares the persisted ints unsigned, so
 * a pm_state that is no state (negative included) steps down into pm_down's fatal end and never indexes
 * pm_delay_up. */
enum nrf_pm_state { PM_ALL_OFF, PM_SYS_OFF, PM_SYS_POWERED, PM_SYS_BOOT_SETUP, PM_SYS_RUNNING };
static const uint64_t pm_delay_up[] = {2, 350, 2, 2, 2};
#define PM_DELAY 2u

static const char *const PM_NAMES[] = {"ALL_OFF", "SYS_OFF", "SYS_POWERED", "SYS_BOOT_SETUP", "SYS_RUNNING"};

/* pm.c pmDeckctrlDfu's cycle: IDLE, then DOWN to SysOff, OFF there for DFU_WAIT_NS, UP to SysRunning, BOOTED for
 * DFU_WAIT_NS, and IDLE again. Persisted as an int, as pm_state is: the STM32's program ends in DOWN, and the nRF51
 * alone's in UP. `dfu_to` is its one mover. */
enum nrf_dfu { NRF_DFU_IDLE, NRF_DFU_DOWN, NRF_DFU_OFF, NRF_DFU_UP, NRF_DFU_BOOTED };

static const char *const DFU_NAMES[] = {"IDLE", "DOWN", "OFF", "UP", "BOOTED"};

/* esb.c's lastSentPacket, the packet the last regular ACK carried: none yet, the 1-byte null ACK, the service packet
 * or a TX queue's packet. Persisted as one int, the queue's index for a queued packet, else one of the LAST_SENT_*
 * values; `sent` is its one reader. */
enum nrf_sent { SENT_NONE, SENT_ACK, SENT_SERVICE, SENT_QUEUED };
static const char *const SENT_NAMES[] = {"NONE", "ACK", "SERVICE", "QUEUED"};
enum { LAST_SENT_NONE = -1, LAST_SENT_ACK = TXQ_LEN, LAST_SENT_SERVICE = TXQ_LEN + 1 };

/* main.c handleBootloaderCmd's reset: IDLE, then ARMED by RESET_INIT, then RESET's 100 ms block before the nRF resets
 * to its firmware or into its bootloader (the two pending phases); the reset ends the program, and a fresh nRF is IDLE
 * again. Persisted in the three flags it always was (reset_init, reset_pending, reset_to_bootloader: the persist area's
 * layout), so `reset_phase` is their one decoder and `reset_to` their one writer. The program's power-on decodes the
 * three once, and `resetting`, on every pass, then reads reset_pending alone: after the power-on nothing but reset_to
 * writes them, so flags that are no phase could only come from the persist area, where that decoding finds them. */
enum nrf_reset { NRF_RESET_IDLE, NRF_RESET_ARMED, NRF_RESET_TO_FIRMWARE, NRF_RESET_TO_BOOTLOADER };

static const char *const RESET_NAMES[] = {"IDLE", "ARMED", "TO_FIRMWARE", "TO_BOOTLOADER"};
enum { BOOT_RESET_INIT = 0xFF, BOOT_RESET = 0xF0, BOOT_ALLOFF = 0x01, BOOT_SYSOFF = 0x02, BOOT_SYSON = 0x03,
       BOOT_GETVBAT = 0x04, BOOT_LED_ON = 0x05, BOOT_LED_OFF = 0x06, BOOT_STM32_DFU = 0x07 };
/* syslink.c's receiver, a frame's bytes in order (the STM32's uart_syslink.c names them waitForFirstStart ...
 * waitForChksum2; the nRF's syslink.c, not read here, is taken to be the same). Persisted as the int rx_state, as
 * -fshort-enums would make the enum one byte. receive_byte moves it by plain assignment, as it runs for every byte,
 * each under the case of the state it leaves, and SYSON's syslinkReset returns it to RX_FIRST_START from any; a value
 * that is no state ends the program. */
enum nrf_rx { RX_FIRST_START, RX_SECOND_START, RX_TYPE, RX_LENGTH, RX_DATA, RX_CKSUM1, RX_CKSUM2 };

typedef struct {
    uint8_t size;
    uint8_t data[RTB_ESB_MAX];
} esb_packet;

/* Everything that survives the program's restarts, the nRF51 running on: no pointers. Deadlines are on the nRF's
 * clock (ns since its power-on). */
static struct {
    uint64_t epoch_ns;    /* the nRF's clock at this program's t = 0 */
    uint64_t startup_ms;  /* mainloop's startupTime */
    /* pm.c */
    int pm_state, pm_target; /* enum nrf_pm_state */
    uint64_t pm_last_ms;  /* pmProcess's lastTick */
    int stm32_lost_power; /* the STM32's supply went off since it last ran */
    /* the hold (RTB's) */
    int stm32_ready;        /* the STM32's run has told RADIO_READY */
    uint64_t hold_ns;       /* the last hold's length, 0 after a run that did */
    uint64_t held_until_ns; /* when it ends */
    /* main.c handleBootloaderCmd's reset (enum nrf_reset, with reset_init) */
    int reset_pending, reset_to_bootloader;
    uint64_t reset_at_ns; /* pending: when the nRF resets */
    /* pm.c pmDeckctrlDfu */
    int dfu;               /* enum nrf_dfu */
    uint64_t dfu_until_ns; /* OFF, BOOTED: when its wait ends */
    /* esb.c's RX queue: the packets waiting for a blocked main loop */
    esb_packet rx[RXQ_LEN - 1];
    int rxq_count;
    /* memory.c's answer still to come, OW_SCAN's or OW_WRITE's, or 0. One is enough: the STM32 waits for a command's
     * answer before it sends the next (ow_syslink.c's lock), and one it left behind by restarting gives way */
    int ow_pending;
    uint64_t ow_at_ns;
    /* syslink.c */
    int syslink_active;
    int rx_state, rx_step; /* rx_state: enum nrf_rx */
    uint8_t rx_type, rx_length, ck_a, ck_b, ck1_errors, ck2_errors;
    uint8_t rx_data[SYSLINK_MTU]; /* slRxPacket.data, which the 1-wire answers reuse */
    /* main.c */
    int ble_enabled, radio_ready, gate_open, autoupdate, reset_init;
    uint64_t syson_ms, vbat_send_ms, rssi_send_ms;
    uint8_t rssi;
    int probe_address, probe_channel, probe_rate;
    float vbat;
    /* esb.c */
    int channel, datarate, contwave;
    uint64_t address;
    int has_safelink, curr_up, curr_down;
    esb_packet tx[TXQ_LEN];
    int txq_head, txq_tail;
    esb_packet ack_packet, service_packet;
    int service_pending, last_sent; /* last_sent: enum nrf_sent's encoding */
} nrf;
_Static_assert(sizeof(nrf) <= RTB_PERSIST_NRF51, "the nRF51's state fits its persist area");

/* What does not persist: rebuilt at each power-on of the program, or ended with it */
static uint8_t ow_cache[OW_MAX_CACHED * OW_CACHE_ENTRY];
static int n_memory;
static rtb_event ow_event, reset_event; /* the persisted deadlines, armed on this program's clock */
static int rebooted;      /* the nRF reset itself: the next program's nRF is a fresh one */
static rtb_ns rebooted_at; /* when, on this program's clock */

static uint64_t nrf_ns(void) { return nrf.epoch_ns + rtb_now(); }
static uint64_t nrf_ms(void) { return nrf_ns() / RTB_NS_PER_MS; }

/* ---- Syslink out (syslink.c syslinkSend) ---- */

static void syslink_send(uint8_t type, const uint8_t *data, uint8_t length)
{
    if (!nrf.syslink_active || !rtb_chips_stm32_runs()) /* not running, it hears nothing on its UART */
        return;
    uint8_t frame[SYSLINK_MTU + 6];
    uint8_t a = 0, b = 0;
    frame[0] = SYSLINK_START_BYTE1;
    frame[1] = SYSLINK_START_BYTE2;
    frame[2] = type;
    frame[3] = length;
    memcpy(&frame[4], data, length);
    for (int i = 2; i < 4 + length; i++) {
        a = (uint8_t)(a + frame[i]);
        b = (uint8_t)(b + a);
    }
    frame[4 + length] = a;
    frame[5 + length] = b;
    rtb_syslink_send(frame, (size_t)length + 6u);
}

/* ---- Power (pm.c) ---- */

static void sample_vbat(float volts)
{
    int32_t raw = rtb_quantize((double)volts / (1.2 * (double)VBAT_FACTOR) * 1023.0, 0, 1023);
    nrf.vbat = (float)((double)(float)(raw / 1023.0) * 1.2 * (double)VBAT_FACTOR); /* pm.c pmProcess */
}

static void put_float(uint8_t *p, float f) { memcpy(p, &f, sizeof(f)); }

/* The hold (see Power): whether it is on */
static int held(void) { return nrf_ns() < nrf.held_until_ns; }

/* The STM32's run ends, its clock moved on to the next program's start: the hold that follows it */
static void hold_after_run(void)
{
    if (nrf.stm32_ready)
        nrf.hold_ns = 0;
    else if (nrf.hold_ns == 0)
        nrf.hold_ns = HOLD_MIN_NS;
    else if (nrf.hold_ns < HOLD_MAX_NS)
        nrf.hold_ns *= 2;
    nrf.held_until_ns = nrf.epoch_ns + nrf.hold_ns;
    nrf.stm32_ready = 0;
}

/* One step up: the state entered switches its pins on (statesFunctions[state].call(true)). AllOff is never left
 * upwards: the nRF's system off ends the program on the way into it. */
static void pm_up(void)
{
    switch (nrf.pm_state) {
    case PM_SYS_OFF: /* pmPowerSystem(true): the supply on with the reset held */
        nrf.pm_state = PM_SYS_POWERED;
        return;
    case PM_SYS_POWERED: /* pmSysBoot(true): BOOT0 and the UART */
        nrf.pm_state = PM_SYS_BOOT_SETUP;
        return;
    case PM_SYS_BOOT_SETUP: /* pmRunSystem(true): the STM32's reset released */
        nrf.pm_state = PM_SYS_RUNNING;
        if (held())
            return; /* rtb_nrf51_tick starts the STM32 when the hold ends */
        rtb_exchange_end(RTB_STATUS_POWER, "nRF51: SysBootSetup -> SysRunning (pm.c): the STM32 starts");
    case PM_ALL_OFF:
    case PM_SYS_RUNNING:
    default:
        rtb_no_move("nRF51 power", RTB_NAMES(PM_NAMES), nrf.pm_state, nrf.pm_state + 1); /* pm.c has no step up */
    }
}

/* One step down: the state left switches its pins off (statesFunctions[state].call(false)) */
static void pm_down(void)
{
    switch (nrf.pm_state) {
    case PM_SYS_RUNNING: /* pmRunSystem(false) */
        nrf.pm_state = PM_SYS_BOOT_SETUP;
        if (!rtb_chips_stm32_runs())
            return; /* the hold was on: its program had ended */
        rtb_exchange_end(RTB_STATUS_POWER, "nRF51: SysRunning -> SysBootSetup (pm.c): the STM32 held in reset");
    case PM_SYS_BOOT_SETUP: /* pmSysBoot(false), the UART off */
        nrf.pm_state = PM_SYS_POWERED;
        return;
    case PM_SYS_POWERED: /* pmPowerSystem(false) */
        nrf.stm32_lost_power = 1;
        nrf.pm_state = PM_SYS_OFF;
        return;
    case PM_SYS_OFF: /* pmNrfPower(false): the nRF's system off, never to return */
        rtb_exchange_end(RTB_STATUS_OFF, "nRF51: SysOff -> AllOff (pm.c pmNrfPower): the drone is off");
    case PM_ALL_OFF:
    default:
        rtb_no_move("nRF51 power", RTB_NAMES(PM_NAMES), nrf.pm_state, nrf.pm_state - 1); /* pm.c has no step down */
    }
}

static void pm_process(uint64_t ms)
{
    unsigned state = (unsigned)nrf.pm_state, target = (unsigned)nrf.pm_target;
    int up = target > state; /* a state that is no state is above every target (each one a state): never an index */
    if (ms - nrf.pm_last_ms <= (up ? pm_delay_up[state] : PM_DELAY))
        return;
    nrf.pm_last_ms = ms;
    if (up)
        pm_up();
    else if (target < state)
        pm_down();
}

/* ---- ESB (esb.c) ---- */

static void embed_safelink(esb_packet *p)
{
    p->data[0] = (uint8_t)((p->data[0] & 0xF3) | nrf.curr_up << 3 | nrf.curr_down << 2);
}

static enum nrf_sent sent(void)
{
    switch (nrf.last_sent) {
    case LAST_SENT_NONE:
        return SENT_NONE;
    case LAST_SENT_ACK:
        return SENT_ACK;
    case LAST_SENT_SERVICE:
        return SENT_SERVICE;
    default:
        if (nrf.last_sent < 0 || nrf.last_sent >= TXQ_LEN)
            rtb_fatal("nRF51: the ESB packet sent last is %d, no packet's", nrf.last_sent);
        return SENT_QUEUED;
    }
}

static esb_packet *sent_packet(void)
{
    enum nrf_sent last = sent();
    switch (last) {
    case SENT_ACK:
        return &nrf.ack_packet;
    case SENT_SERVICE:
        return &nrf.service_packet;
    case SENT_QUEUED:
        return &nrf.tx[nrf.last_sent];
    case SENT_NONE:
    default:
        rtb_refused("nRF51 ESB", "retry", RTB_NAMES(SENT_NAMES), (int)last);
    }
}

/* setupTx: the packet the ACK carries */
static const esb_packet *setup_tx(int retry, int empty)
{
    if (!empty && retry)
        return sent_packet();
    if (!empty) {
        if (sent() != SENT_ACK && nrf.txq_head != nrf.txq_tail)
            nrf.txq_tail = (nrf.txq_tail + 1) % TXQ_LEN; /* "TX payload has been sent" */
        if (nrf.service_pending) {
            nrf.service_pending = 0;
            nrf.last_sent = LAST_SENT_SERVICE;
            return &nrf.service_packet;
        }
        if (nrf.txq_tail != nrf.txq_head) {
            if (nrf.has_safelink)
                embed_safelink(&nrf.tx[nrf.txq_tail]);
            nrf.last_sent = nrf.txq_tail;
            return &nrf.tx[nrf.txq_tail];
        }
        nrf.ack_packet.size = 1;
        nrf.ack_packet.data[0] = 0xF3;
        if (nrf.has_safelink)
            embed_safelink(&nrf.ack_packet);
        nrf.last_sent = LAST_SENT_ACK;
        return &nrf.ack_packet;
    }
    nrf.ack_packet.size = 0; /* the empty ACK, sent from the null ACK's buffer; last_sent stays */
    return &nrf.ack_packet;
}

static esb_packet *tx_slot(void)
{
    return (nrf.txq_head + 1) % TXQ_LEN != nrf.txq_tail ? &nrf.tx[nrf.txq_head] : NULL;
}

static void tx_push(void) { nrf.txq_head = (nrf.txq_head + 1) % TXQ_LEN; }

static int hears(void)
{
    return nrf.gate_open && !nrf.contwave && nrf.channel == LINK_CHANNEL && nrf.datarate == LINK_DATARATE &&
           nrf.address == LINK_ADDRESS;
}

static void set_channel(int channel)
{
    if (nrf.channel < 126) /* esbSetChannel tests the old channel, as written */
        nrf.channel = channel;
}

/* ---- The reset (main.c handleBootloaderCmd) ---- */

static enum nrf_reset reset_phase(void)
{
    if (nrf.reset_pending == 0 && nrf.reset_to_bootloader == 0 && (nrf.reset_init == 0 || nrf.reset_init == 1))
        return nrf.reset_init ? NRF_RESET_ARMED : NRF_RESET_IDLE;
    if (nrf.reset_init == 1 && nrf.reset_pending == 1 && nrf.reset_to_bootloader == 0)
        return NRF_RESET_TO_FIRMWARE;
    if (nrf.reset_init == 1 && nrf.reset_pending == 1 && nrf.reset_to_bootloader == 1)
        return NRF_RESET_TO_BOOTLOADER;
    rtb_fatal("nRF51: the reset's flags are RESET_INIT %d, pending %d, to the bootloader %d: no phase's",
              nrf.reset_init, nrf.reset_pending, nrf.reset_to_bootloader);
}

/* RESET_INIT arms the reset (again, if it is armed); RESET, once armed, starts its 100 ms block */
static void reset_to(enum nrf_reset next)
{
    enum nrf_reset from = reset_phase();
    switch (next) {
    case NRF_RESET_ARMED:
        if (from != NRF_RESET_IDLE && from != NRF_RESET_ARMED)
            break;
        nrf.reset_init = 1;
        return;
    case NRF_RESET_TO_FIRMWARE:
    case NRF_RESET_TO_BOOTLOADER:
        if (from != NRF_RESET_ARMED)
            break;
        nrf.reset_pending = 1;
        nrf.reset_to_bootloader = next == NRF_RESET_TO_BOOTLOADER;
        return;
    case NRF_RESET_IDLE:
    default:
        break;
    }
    rtb_no_move("nRF51 reset", RTB_NAMES(RESET_NAMES), (int)from, (int)next);
}

/* A reset pending: the main loop blocked in RESET's msDelay(100). It runs every tick, every uplink and every syslink
 * frame, so it reads the one flag: reset_pending is 1 exactly in the two pending phases (reset_to), and the program's
 * power-on decodes all three through reset_phase, so flags that are no phase end the program before any pass. */
static int resetting(void) { return nrf.reset_pending; }

/* ---- DeckCtrl DFU (pm.c pmDeckctrlDfu) ---- */

/* Each phase is left for the one after it, the last for the first */
static void dfu_to(enum nrf_dfu next)
{
    if (nrf.dfu < NRF_DFU_IDLE || nrf.dfu > NRF_DFU_BOOTED ||
        (int)next != (nrf.dfu == NRF_DFU_BOOTED ? NRF_DFU_IDLE : nrf.dfu + 1))
        rtb_no_move("nRF51 DeckCtrl DFU", RTB_NAMES(DFU_NAMES), nrf.dfu, (int)next);
    nrf.dfu = (int)next;
    if (next == NRF_DFU_DOWN)
        nrf.pm_target = PM_SYS_OFF;
    else if (next == NRF_DFU_UP)
        nrf.pm_target = PM_SYS_RUNNING;
    else if (next != NRF_DFU_IDLE)
        nrf.dfu_until_ns = nrf_ns() + DFU_WAIT_NS;
}

/* The main loop is blocked: in RESET's msDelay(100), or in pmDeckctrlDfu */
static int blocked(void) { return resetting() || nrf.dfu != NRF_DFU_IDLE; }

/* ---- The main loop (main.c) ---- */

/* esbAllowStart: the radio's start gate, which main_loop_pass latches open once per nRF power-on */
static int start_gate_due(uint64_t ms)
{
    return nrf.radio_ready || ms >= nrf.startup_ms + RADIO_DISABLED_TIMEOUT_MS;
}

/* The forwarding gate: radio packets go on to the STM32 once RADIO_READY has come or 3 s after the last SYSON */
static int forwarding_open(void)
{
    return nrf.radio_ready || nrf_ms() >= nrf.syson_ms + RADIO_DISABLED_TIMEOUT_MS;
}

static void main_loop_packet(const uint8_t *d, uint32_t len);

/* A pass while pmDeckctrlDfu blocks the main loop: the power step that is due, or the wait's end. Once the cycle has
 * ended the main loop takes the packets its radio queued; after a RESET among them, the rest wait for the reset that
 * clears them. A step may end the program, whose next one's passes go on from it. */
static void dfu_pass(void)
{
    if (nrf.dfu == NRF_DFU_DOWN || nrf.dfu == NRF_DFU_UP) {
        if (nrf.pm_state != nrf.pm_target)
            pm_process(nrf_ms());
        if (nrf.pm_state == nrf.pm_target)
            dfu_to(nrf.dfu == NRF_DFU_DOWN ? NRF_DFU_OFF : NRF_DFU_BOOTED);
    } else if (nrf_ns() >= nrf.dfu_until_ns) {
        dfu_to(nrf.dfu == NRF_DFU_OFF ? NRF_DFU_UP : NRF_DFU_IDLE);
    }
    int taken = 0;
    while (taken < nrf.rxq_count && !blocked()) {
        main_loop_packet(nrf.rx[taken].data, nrf.rx[taken].size);
        taken++;
    }
    nrf.rxq_count -= taken;
    memmove(nrf.rx, &nrf.rx[taken], (size_t)nrf.rxq_count * sizeof(nrf.rx[0]));
}

static void main_loop_pass(void)
{
    if (resetting())
        return;
    if (nrf.dfu != NRF_DFU_IDLE) {
        dfu_pass();
        return;
    }
    uint64_t ms = nrf_ms();
    if (!nrf.gate_open && start_gate_due(ms))
        nrf.gate_open = 1;
    if (nrf.autoupdate) {
        if (ms >= nrf.vbat_send_ms + SEND_PERIOD_MS) {
            nrf.vbat_send_ms = ms;
            uint8_t d[9];
            d[0] = POWER_FLAGS;
            put_float(&d[1], nrf.vbat);
            put_float(&d[5], 0.0f); /* iSet (assumed: not charging) */
            syslink_send(SYSLINK_PM_BATTERY_STATE, d, sizeof(d));
        }
        if (ms >= nrf.rssi_send_ms + 10u) {
            nrf.rssi_send_ms = ms;
            syslink_send(SYSLINK_RADIO_RSSI, &nrf.rssi, 1);
        }
    }
    pm_process(ms); /* last, as in mainloop: a step may end the program */
}

static void reset_now(void *arg)
{
    (void)arg;
    enum nrf_reset phase = reset_phase();
    switch (phase) {
    case NRF_RESET_TO_BOOTLOADER:
        rtb_exchange_end(RTB_STATUS_BOOTLOADER, "nRF51: reset into its bootloader (ESB bootloader RESET)");
    case NRF_RESET_TO_FIRMWARE:
        rebooted = 1;
        rebooted_at = rtb_now();
        rtb_exchange_end(RTB_STATUS_POWER, "nRF51: reset (ESB bootloader RESET), the STM32's supply off with it");
    case NRF_RESET_IDLE:
    case NRF_RESET_ARMED:
    default:
        rtb_refused("nRF51 reset", "deadline", RTB_NAMES(RESET_NAMES), (int)phase);
    }
}

static void bootloader_command(const uint8_t *d, uint32_t len)
{
    esb_packet *pk;
    switch (d[2]) {
    case BOOT_RESET_INIT:
        reset_to(NRF_RESET_ARMED);
        if ((pk = tx_slot()) != NULL) {
            pk->size = 9;
            pk->data[0] = 0xFF;
            pk->data[1] = 0xFE;
            pk->data[2] = BOOT_RESET_INIT;
            memcpy(&pk->data[3], device_address, 6);
            tx_push();
        }
        break;
    case BOOT_RESET:
        if (reset_phase() == NRF_RESET_ARMED && len == 4) {
            reset_to(d[3] == 0 ? NRF_RESET_TO_BOOTLOADER : NRF_RESET_TO_FIRMWARE);
            nrf.reset_at_ns = nrf_ns() + RESET_DELAY_NS;
            rtb_event_after(&reset_event, RESET_DELAY_NS, RTB_EVENT_NO_IRQ, reset_now, NULL);
        }
        break;
    case BOOT_ALLOFF:
        nrf.pm_target = PM_ALL_OFF;
        break;
    case BOOT_SYSOFF:
        nrf.syslink_active = 0; /* syslinkDeactivateUntilPacketReceived */
        nrf.pm_target = PM_SYS_OFF;
        break;
    case BOOT_SYSON: /* pmSysBootloader(false): BOOT0 stays low, as everywhere here */
        nrf.rx_state = RX_FIRST_START; /* syslinkReset */
        nrf.radio_ready = 0;
        nrf.syson_ms = nrf_ms();
        nrf.pm_target = PM_SYS_RUNNING;
        break;
    case BOOT_GETVBAT:
        if ((pk = tx_slot()) != NULL) {
            pk->size = 7;
            pk->data[0] = 0xFF;
            pk->data[1] = 0xFE;
            pk->data[2] = BOOT_GETVBAT;
            put_float(&pk->data[3], nrf.vbat);
            tx_push();
        }
        break;
    case BOOT_STM32_DFU:
        rtb_exchange_end(RTB_STATUS_BOOTLOADER, "nRF51: the STM32 put into its ROM bootloader (ESB STM32_DFU)");
    default: /* LED_ON, LED_OFF: the nRF's own LED, which nothing reads */
        break;
    }
}

/* A packet the ESB interrupt queued, taken by the main loop */
static void main_loop_packet(const uint8_t *d, uint32_t len)
{
    nrf.rssi = RSSI_RECEIVED;
    int p2p = len >= 2 && (d[0] & 0xF3) == 0xF3 && (d[1] & 0xF0) == 0x80;
    nrf.ble_enabled = 0; /* disableBle */
    if (len >= 4 && (d[0] & 0xF3) == 0xF3 && d[1] == 0x03) {
        switch (d[2]) { /* handleRadioCmd */
        case 1:
            set_channel(d[3]);
            break;
        case 2:
            nrf.datarate = d[3];
            break;
        default: /* 3, the TX power: no effect modelled */
            break;
        }
    } else if (len > 2 && (d[0] & 0xF3) == 0xF3 && d[1] == 0xFE) {
        bootloader_command(d, len);
    } else if (forwarding_open()) {
        if (!p2p) {
            syslink_send(SYSLINK_RADIO_RAW, d, (uint8_t)len);
        } else {
            uint8_t out[RTB_ESB_MAX];
            out[0] = d[1] & 0x0F;
            out[1] = nrf.rssi;
            memcpy(&out[2], &d[2], len - 2);
            syslink_send(SYSLINK_RADIO_P2P, out, (uint8_t)len);
        }
    }
}

/* The ESB interrupt for one uplink: the ACK (if any) into DONE, the packet to the main loop */
static void radio(const uint8_t *d, uint32_t len, rtb_done *done)
{
    if (len == 0 || len > RTB_ESB_MAX)
        rtb_fatal("nRF51: an ESB uplink of %u bytes", (unsigned)len);
    if (!hears())
        return;
    int null_header = (d[0] & 0xF3) == 0xF3;
    int queue = 0;
    const esb_packet *reply;
    if (len >= 3 && null_header && d[1] == 0xFE && d[2] == 0x04) { /* battery query */
        nrf.service_packet.size = 7;
        nrf.service_packet.data[0] = 0xFF;
        nrf.service_packet.data[1] = 0xFE;
        nrf.service_packet.data[2] = 0x04;
        put_float(&nrf.service_packet.data[3], nrf.vbat);
        nrf.service_pending = 1;
        reply = setup_tx(0, 0);
    } else if (len == 3 && null_header && d[1] == 0x05) { /* safelink */
        nrf.has_safelink = d[2] != 0;
        nrf.service_packet.size = 3;
        memcpy(nrf.service_packet.data, d, 3);
        nrf.service_pending = 1;
        reply = setup_tx(0, 0);
        nrf.curr_down = 1;
        nrf.curr_up = 1;
    } else if (nrf.rxq_count == RXQ_LEN - 1) { /* the RX queue full: dropped, no ACK */
        return;
    } else if (len >= 2 && null_header && (d[1] & 0xF0) == 0x80) { /* P2P */
        reply = setup_tx(0, 1);
        queue = 1;
    } else if (len >= 2 && null_header && d[1] == 0xFE) { /* bootloader */
        reply = setup_tx(0, 0);
        queue = 1;
    } else if (len >= 4 && null_header && d[1] == 0x03) { /* radio command */
        reply = setup_tx(0, 1);
        queue = 1;
    } else if (len >= 2 && null_header) { /* other null packets: dropped */
        reply = setup_tx(0, 1);
    } else {
        if (!nrf.has_safelink || (d[0] & 0x08) != nrf.curr_up << 3) {
            queue = 1;
            nrf.curr_up = 1 - nrf.curr_up;
        }
        if (!nrf.has_safelink || (d[0] & 0x04) != nrf.curr_down << 2) {
            nrf.curr_down = 1 - nrf.curr_down;
            reply = setup_tx(0, 0);
        } else {
            reply = setup_tx(1, 0);
        }
    }
    done->ack_present = 1;
    done->ack_len = reply->size;
    memcpy(done->ack, reply->data, reply->size);
    if (!queue)
        return;
    if (blocked()) { /* the packet waits for the main loop; a reset clears the queue */
        nrf.rx[nrf.rxq_count].size = (uint8_t)len;
        memcpy(nrf.rx[nrf.rxq_count].data, d, len);
        nrf.rxq_count++;
    } else {
        main_loop_packet(d, len);
    }
}

/* ---- 1-wire (memory.c) ---- */

static void build_cache(void)
{
    memset(ow_cache, 0, sizeof(ow_cache));
    n_memory = rtb_ds28e05_count();
    for (int i = 0; i < n_memory && i < OW_MAX_CACHED; i++) {
        rtb_ds28e05_rom(i, &ow_cache[i * OW_CACHE_ENTRY]);
        rtb_ds28e05_read(i, 0, &ow_cache[i * OW_CACHE_ENTRY + 8], RTB_DS28E05_SIZE);
    }
}

/* The answer that was still to come: a SCAN's count of the memories, or a WRITE's failure (-1) */
static void ow_answer(void *arg)
{
    (void)arg;
    uint8_t type = (uint8_t)nrf.ow_pending;
    uint8_t d = type == SYSLINK_OW_SCAN ? (uint8_t)n_memory : 0xFF;
    nrf.ow_pending = 0;
    syslink_send(type, &d, 1);
}

static void ow_answer_after(uint8_t type, rtb_ns delay)
{
    nrf.ow_pending = type;
    nrf.ow_at_ns = nrf_ns() + delay;
    rtb_event_after(&ow_event, delay, RTB_EVENT_NO_IRQ, ow_answer, NULL);
}

/* memorySyslink: answers in place in the received packet's buffer, as there; returns the answer's length, 0 for one
 * still to come (ow_answer) */
static uint8_t one_wire(uint8_t type, uint8_t *data)
{
    uint8_t nmem = data[0];
    switch (type) {
    case SYSLINK_OW_SCAN:
        if (!nrf.ble_enabled) {
            build_cache(); /* owScan: the same memories again */
            ow_answer_after(type, OW_SCAN_DELAY_NS);
            return 0;
        }
        data[0] = (uint8_t)n_memory;
        return 1;
    case SYSLINK_OW_GETINFO:
        if (nmem < n_memory) {
            if (nrf.ble_enabled)
                memcpy(&data[1], &ow_cache[nmem * OW_CACHE_ENTRY], 8);
            else
                rtb_ds28e05_rom(nmem, &data[1]);
            return 1 + 8;
        }
        data[0] = 0xFF; /* -1: cannot select the memory */
        return 1;
    case SYSLINK_OW_READ: {
        uint32_t address = (uint32_t)data[1] | (uint32_t)data[2] << 8;
        if (nmem < n_memory) {
            if (nrf.ble_enabled) {
                uint32_t from = nmem * OW_CACHE_ENTRY + 8u + address; /* runs on into the next entry, as there */
                for (uint32_t i = 0; i < 29; i++) /* past the cache (2026.08 never asks): 0xFF, assumed */
                    data[3 + i] = from + i < sizeof(ow_cache) ? ow_cache[from + i] : 0xFF;
            } else {
                rtb_ds28e05_read(nmem, address, &data[3], 29);
            }
            return 32;
        }
        data[0] = 0xFF;
        return 1;
    }
    default: /* SYSLINK_OW_WRITE */
        if (nrf.ble_enabled) {
            data[0] = 0xFE; /* -2: no writes while BLE is on */
            return 1;
        }
        if (nmem < n_memory) {
            ow_answer_after(type, OW_WRITE_DELAY_NS);
            return 0;
        }
        data[0] = 0xFF; /* -1: cannot select the memory */
        return 1;
    }
}

/* ---- Syslink in (syslink.c syslinkReceive; main.c handleSyslinkEvents) ---- */

static void echo(uint8_t type, const uint8_t *data, uint8_t length) { syslink_send(type, data, length); }

static void handle_frame(uint8_t type, uint8_t length)
{
    uint8_t *d = nrf.rx_data;
    switch (type) {
    case SYSLINK_RADIO_RAW: {
        if (length > RTB_ESB_MAX) {
            rtb_log("nRF51: a %u-byte RADIO_RAW, longer than an ESB packet, dropped", (unsigned)length);
            break;
        }
        esb_packet *pk = tx_slot();
        if (pk == NULL) {
            rtb_log("nRF51: TX queue full, a %u-byte RADIO_RAW dropped", (unsigned)length);
            break;
        }
        pk->size = length;
        memcpy(pk->data, d, length);
        tx_push();
        break;
    }
    case SYSLINK_RADIO_CHANNEL:
        if (length == 1) {
            set_channel(d[0]);
            echo(type, d, 1);
            nrf.probe_channel = 1;
        }
        break;
    case SYSLINK_RADIO_DATARATE:
        if (length == 1) {
            nrf.datarate = d[0];
            echo(type, d, 1);
            nrf.probe_rate = 1;
        }
        break;
    case SYSLINK_RADIO_CONTWAVE:
        if (length == 1) {
            nrf.contwave = d[0] != 0;
            echo(type, d, 1);
        }
        break;
    case SYSLINK_RADIO_ADDRESS:
        if (length == 5) {
            uint64_t address = 0;
            for (int i = 4; i >= 0; i--)
                address = address << 8 | d[i];
            nrf.address = address;
            echo(type, d, 5);
            nrf.probe_address = 1;
        }
        break;
    case SYSLINK_RADIO_POWER:
        if (length == 1)
            echo(type, d, 1); /* the TX power: no effect modelled */
        break;
    case SYSLINK_PM_ONOFF_SWITCHOFF:
        nrf.pm_target = PM_ALL_OFF;
        break;
    case SYSLINK_PM_ONOFF_STM_OFF:
        nrf.pm_target = PM_SYS_OFF;
        break;
    case SYSLINK_OW_GETINFO:
    case SYSLINK_OW_READ:
    case SYSLINK_OW_SCAN:
    case SYSLINK_OW_WRITE: {
        uint8_t answer = one_wire(type, d);
        if (answer > 0)
            syslink_send(type, d, answer);
        break;
    }
    case SYSLINK_RADIO_P2P_BROADCAST: /* sent, and heard by no one */
        nrf.ble_enabled = 0;              /* disableBle */
        break;
    case SYSLINK_SYS_NRF_VERSION: {
        uint8_t v[SYSLINK_MTU];
        size_t n = strlen(NRF_TAG);
        memcpy(v, NRF_TAG, n); /* V_MODIFIED false: no '*' */
        v[n++] = ' ';
        v[n++] = '(';
        memcpy(&v[n], PLATFORM, 4);
        n += 4;
        v[n++] = ')';
        v[n++] = '\0';
        syslink_send(SYSLINK_SYS_NRF_VERSION, v, (uint8_t)n);
        break;
    }
    case SYSLINK_PM_BATTERY_AUTOUPDATE:
        nrf.autoupdate = 1;
        break;
    case SYSLINK_RADIO_READY:
        nrf.radio_ready = 1;
        nrf.stm32_ready = 1;
        syslink_send(SYSLINK_RADIO_READY, d, 0);
        break;
    case SYSLINK_PM_DECKCTRL_DFU:
        if (nrf.dfu == NRF_DFU_IDLE)
            dfu_to(NRF_DFU_DOWN);
        break;
    case SYSLINK_DEBUG_PROBE: {
        uint8_t p[8] = {(uint8_t)nrf.probe_address, (uint8_t)nrf.probe_channel, (uint8_t)nrf.probe_rate,
                        0 /* uartDropped */, 0 /* uartGetError */, 0 /* uartGetErrorCount */, nrf.ck1_errors,
                        nrf.ck2_errors};
        syslink_send(SYSLINK_DEBUG_PROBE, p, sizeof(p));
        break;
    }
    default: /* PM_SHUTDOWN_ACK with no shutdown requested, PM_LED_ON/OFF, and types the nRF ignores */
        break;
    }
}

static void receive_byte(uint8_t c)
{
    switch (nrf.rx_state) {
    case RX_FIRST_START:
        nrf.rx_state = c == SYSLINK_START_BYTE1 ? RX_SECOND_START : RX_FIRST_START;
        break;
    case RX_SECOND_START:
        nrf.rx_state = c == SYSLINK_START_BYTE2 ? RX_TYPE : RX_FIRST_START;
        break;
    case RX_TYPE:
        nrf.rx_type = c;
        nrf.ck_a = c;
        nrf.ck_b = c;
        nrf.rx_state = RX_LENGTH;
        break;
    case RX_LENGTH:
        nrf.rx_length = c;
        nrf.ck_a = (uint8_t)(nrf.ck_a + c);
        nrf.ck_b = (uint8_t)(nrf.ck_b + nrf.ck_a);
        nrf.rx_step = 0;
        if (c > 0 && c <= SYSLINK_MTU)
            nrf.rx_state = RX_DATA;
        else
            nrf.rx_state = c > SYSLINK_MTU ? RX_FIRST_START : RX_CKSUM1;
        break;
    case RX_DATA:
        nrf.rx_data[nrf.rx_step] = c;
        nrf.ck_a = (uint8_t)(nrf.ck_a + c);
        nrf.ck_b = (uint8_t)(nrf.ck_b + nrf.ck_a);
        if (++nrf.rx_step >= nrf.rx_length)
            nrf.rx_state = RX_CKSUM1;
        break;
    case RX_CKSUM1:
        if (c == nrf.ck_a) {
            nrf.rx_state = RX_CKSUM2;
        } else {
            nrf.ck1_errors++;
            nrf.rx_state = RX_FIRST_START;
        }
        break;
    case RX_CKSUM2:
        nrf.rx_state = RX_FIRST_START;
        if (c != nrf.ck_b) {
            nrf.ck2_errors++;
            break;
        }
        nrf.syslink_active = 1;
        handle_frame(nrf.rx_type, nrf.rx_length);
        main_loop_pass();
        break;
    default:
        rtb_fatal("nRF51: the syslink receiver's state is %d, no state's", nrf.rx_state);
    }
}

void rtb_nrf51_receive(const uint8_t *frame, size_t len)
{
    if (resetting())
        return; /* the main loop is blocked: the bytes wait in the UART's queue until the reset clears it */
    for (size_t i = 0; i < len; i++)
        receive_byte(frame[i]);
}

/* ---- The board's side ---- */

/* The nRF51 at its power-on or its reset (main.c, pm.c pmInit, esb.c, syslink.c): the STM32 unpowered, the state
 * machine bound for SysRunning (main.c: GPREGRET's bit 0 is clear, the nRF never having been in system off) */
static void nrf_boot(void)
{
    memset(&nrf, 0, sizeof(nrf));
    nrf.startup_ms = NRF_LOOP_MS;
    nrf.pm_state = PM_SYS_OFF;
    nrf.pm_target = PM_SYS_RUNNING;
    nrf.stm32_lost_power = 1;
    nrf.ble_enabled = 1;
    nrf.vbat_send_ms = STARTUP_DELAY_MS;
    nrf.rssi_send_ms = STARTUP_DELAY_MS;
    nrf.channel = LINK_CHANNEL;
    nrf.datarate = LINK_DATARATE;
    nrf.address = LINK_ADDRESS;
    nrf.curr_up = 1;
    nrf.curr_down = 1;
    nrf.last_sent = LAST_SENT_NONE;
}

/* A persisted deadline on this program's clock: one that fell due between the programs is due at once */
static rtb_ns program_time(uint64_t at_ns) { return at_ns > nrf.epoch_ns ? at_ns - nrf.epoch_ns : 0; }

enum rtb_stm32 rtb_nrf51_power_on(rtb_persist *persist)
{
    build_cache();
    rebooted = 0;
    if (persist->valid & RTB_PERSIST_NRF51_VALID) {
        memcpy(&nrf, persist->nrf51, sizeof(nrf)); /* it ran on through the program's restart */
    } else { /* the episode's first power-on: the STM32's, at the nRF's 357th ms (see Power) */
        nrf_boot();
        nrf.pm_state = PM_SYS_RUNNING;
        nrf.pm_last_ms = NRF_BOOT_MS;
        nrf.epoch_ns = NRF_BOOT_MS * RTB_NS_PER_MS;
    }
    enum nrf_reset reset = reset_phase();
    if (reset == NRF_RESET_TO_FIRMWARE || reset == NRF_RESET_TO_BOOTLOADER)
        rtb_event_at(&reset_event, program_time(nrf.reset_at_ns), RTB_EVENT_NO_IRQ, reset_now, NULL);
    if (nrf.ow_pending)
        rtb_event_at(&ow_event, program_time(nrf.ow_at_ns), RTB_EVENT_NO_IRQ, ow_answer, NULL);
    if (nrf.pm_state != PM_SYS_RUNNING || nrf.epoch_ns < nrf.held_until_ns)
        return RTB_STM32_OFF;
    enum rtb_stm32 stm32 = nrf.stm32_lost_power ? RTB_STM32_POWER_ON : RTB_STM32_ON;
    nrf.stm32_lost_power = 0;
    return stm32;
}

void rtb_nrf51_tick(const rtb_go *go, rtb_done *done)
{
    sample_vbat(go->vbat_v);
    if (go->esb_len > 0)
        radio(go->esb, go->esb_len, done);
    main_loop_pass();
    if (nrf.pm_state == PM_SYS_RUNNING && !rtb_chips_stm32_runs() && !held())
        rtb_exchange_end(RTB_STATUS_RELEASED, "the hold after a failed start ends (RTB's): the STM32 starts");
}

void rtb_nrf51_save(rtb_persist *persist, rtb_ns restart)
{
    if (rebooted) { /* a fresh nRF51, its clock started at the reset */
        nrf_boot();
        nrf.epoch_ns = restart - rebooted_at;
    } else {
        nrf.epoch_ns += restart;
        if (rtb_chips_stm32_runs())
            hold_after_run();
    }
    memcpy(persist->nrf51, &nrf, sizeof(nrf));
    persist->valid |= RTB_PERSIST_NRF51_VALID;
}
