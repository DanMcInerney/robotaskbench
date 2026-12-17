/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * RTB's one change to how Bitcraze's firmware behaves, a stated deviation: a drone whose setpoint is 2 s old hovers
 * where it is, where 2026.08's supervisor stops its motors and locks it until a reboot (supervisor.c's
 * COMMANDER_WDT_TIMEOUT_SHUTDOWN, supervisor_state_machine.c's free fall and lock). Design note: the
 * lock interferes with testing. A driver that paused for more than 2 s lost the drone for good, and RTB's tools have
 * no reboot.
 *
 * Bitcraze's commander.c is compiled as it is, its commanderGetSetpoint renamed bitcraze_commanderGetSetpoint
 * (tools/fileset.py's RENAMED). This file's commanderGetSetpoint is the one stabilizer.c calls every tick, before the
 * supervisor reads the setpoint's age. It calls Bitcraze's and then, while the supervisor counts the drone as flying
 * and the setpoint is RENEW_AFTER old, renews it:
 *   - a setpoint that asked for flight (a height or a vertical speed, or thrust) becomes a hover where the drone is,
 *     the setpoint cflib's send_hover_setpoint(0, 0, 0, z) gives: no horizontal speed and no yaw rate, at the height
 *     the setpoint held if it held one (an absolute z), else at the height the drone is at when the hover begins;
 *   - a setpoint that asked for none (send_stop_setpoint's, or close_link's zeros) stays as it is, so the motors stay
 *     off, without the lock.
 * Either way it is stamped now, so the supervisor sees a fresh setpoint: Flying, and neither the level-out nor the
 * free fall and lock that follow it at 2 s. The level-out from 0.5 s to 2 s is Bitcraze's, unchanged. Any new setpoint
 * ends the hover, since it is newer than the stale one in the queue. Nothing else changes: the queue keeps the stale
 * setpoint, so commanderGetInactivityTime (pm_stm32f4.c's shutdown on a battery) still counts the real silence; the
 * priority stays its sender's; and a drone that may not fly still gets stabilizer.c's zero setpoint. */
#include <stdbool.h>
#include <stdint.h>

#include "FreeRTOS.h"
#include "task.h"

#include "commander.h"
#include "supervisor.h"

/* supervisor.c's COMMANDER_WDT_TIMEOUT_SHUTDOWN: the supervisor acts on a setpoint older than that, and a renewed one is
 * never older than a tick when it reads it */
#define RENEW_AFTER M2T(2000)

void bitcraze_commanderGetSetpoint(setpoint_t *setpoint, const state_t *state); /* commander.c, renamed */

static uint32_t hoverFor; /* the stale setpoint's timestamp that hoverZ was taken for */
static float hoverZ;      /* the height the hover holds, m */

void commanderGetSetpoint(setpoint_t *setpoint, const state_t *state)
{
    bitcraze_commanderGetSetpoint(setpoint, state);
    const uint32_t now = xTaskGetTickCount();
    if (now - setpoint->timestamp < RENEW_AFTER || !supervisorIsFlying()) {
        return;
    }
    if (setpoint->mode.z != modeDisable || setpoint->thrust > 0.0f) {
        if (hoverFor != setpoint->timestamp) {
            hoverFor = setpoint->timestamp;
            hoverZ = setpoint->mode.z == modeAbs ? setpoint->position.z : state->position.z;
        }
        *setpoint = (setpoint_t){
            .position.z = hoverZ,
            .velocity_body = true,
            .mode.x = modeVelocity,
            .mode.y = modeVelocity,
            .mode.z = modeAbs,
            .mode.yaw = modeVelocity,
        };
    }
    setpoint->timestamp = now;
}
