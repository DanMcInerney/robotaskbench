/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The launcher deck's driver: a CO2 BB launcher its owner built on Bitcraze's prototyping deck and wired to three deck
 * pins. An out-of-tree deck driver, built with Bitcraze's firmware as its
 * out-of-tree build guide says (this directory's Makefile and Kbuild); the firmware's checkout is not touched. The deck's
 * 1-wire memory names it "rtbLauncher" with VID 0, so the firmware finds this driver by that name.
 *
 * The mechanism: a gearmotor turns a cam while IO1 is high. One turn of the cam trips the hammer, which strikes the
 * valve and lets one dose of CO2 behind the BB in the chamber (the shot), then cocks the hammer again, and the feed
 * spring chambers the next BB from the magazine. Two switches report it: IO2 is high while the hammer is cocked, IO4
 * while a BB is in the chamber.
 *
 * A client fires with the parameter launcher.fire = 1 (cflib's cf.param.set_value("launcher.fire", 1)). Within 10 ms
 * the driver clears it, and if the launcher is ready it runs the cam for one turn: on until the hammer has tripped and
 * is cocked again. Nothing happens when it is not ready (no BB chambered, or a turn already running), and the
 * parameter is cleared all the same. A turn that has not cocked the hammer again within a second is a jam: the motor
 * stops and the console says so.
 *
 * Its logs: launcher.ready (cocked, chambered and idle: a fire now shoots), launcher.chambered, and launcher.shots,
 * the hammer's trips since the drone was switched on. Nothing measures the gas left. */

#define DEBUG_MODULE "LAUNCHER"

#include <stdbool.h>
#include <stdint.h>

#include "FreeRTOS.h"
#include "task.h"

#include "debug.h"
#include "deck.h"
#include "log.h"
#include "param.h"
#include "system.h"

#define LAUNCHER_TASK_NAME "LAUNCHER"
#define LAUNCHER_TASK_STACKSIZE (2 * configMINIMAL_STACK_SIZE)
#define LAUNCHER_TASK_PRI 2
#define IDLE_PERIOD_MS 10       /* how often it reads the switches and the fire parameter between shots */
#define TURN_TIMEOUT_MS 1000    /* the cam turns once in about 0.3 s; past this the motor stops: a jam */

static uint8_t fire;
static uint8_t ready;
static uint8_t chambered;
static uint16_t shots;
static bool isInit;

static void readSwitches(void)
{
  chambered = digitalRead(DECK_GPIO_IO4);
  ready = digitalRead(DECK_GPIO_IO2) && chambered;
}

/* One turn of the cam: the motor on until the hammer has tripped (IO2 falls: the shot) and is cocked again (IO2
 * rises). */
static void turnCam(void)
{
  bool tripped = false;
  bool cocked = true;
  ready = 0;
  digitalWrite(DECK_GPIO_IO1, HIGH);
  const TickType_t start = xTaskGetTickCount();
  while (xTaskGetTickCount() - start < M2T(TURN_TIMEOUT_MS)) {
    vTaskDelay(M2T(1));
    cocked = digitalRead(DECK_GPIO_IO2);
    if (!tripped && !cocked) {
      tripped = true;
      shots++;
    }
    if (tripped && cocked) {
      break;
    }
  }
  digitalWrite(DECK_GPIO_IO1, LOW);
  if (!(tripped && cocked)) {
    DEBUG_PRINT("jammed: the hammer did not %s within %d ms\n", tripped ? "cock again" : "trip", TURN_TIMEOUT_MS);
  }
}

static void launcherTask(void *arg)
{
  systemWaitStart();
  while (1) {
    vTaskDelay(M2T(IDLE_PERIOD_MS));
    readSwitches();
    if (fire) {
      fire = 0;
      if (ready) {
        turnCam();
        readSwitches();
      }
    }
  }
}

static void launcherInit(DeckInfo *info)
{
  if (isInit) {
    return;
  }
  pinMode(DECK_GPIO_IO1, OUTPUT);
  digitalWrite(DECK_GPIO_IO1, LOW);
  pinMode(DECK_GPIO_IO2, INPUT_PULLDOWN);
  pinMode(DECK_GPIO_IO4, INPUT_PULLDOWN);
  xTaskCreate(launcherTask, LAUNCHER_TASK_NAME, LAUNCHER_TASK_STACKSIZE, NULL, LAUNCHER_TASK_PRI, NULL);
  isInit = true;
}

static bool launcherTest(void)
{
  return isInit;
}

static const DeckDriver launcherDriver = {
  .vid = 0,
  .pid = 0,
  .name = "rtbLauncher",
  .usedGpio = DECK_USING_IO_1 | DECK_USING_IO_2 | DECK_USING_IO_4,
  .init = launcherInit,
  .test = launcherTest,
};

DECK_DRIVER(launcherDriver);

/**
 * The launcher deck: fire one shot.
 */
PARAM_GROUP_START(launcher)
/**
 * @brief Set to 1 to fire one shot if the launcher is ready; the driver sets it back to 0 within 10 ms
 */
PARAM_ADD(PARAM_UINT8, fire, &fire)
PARAM_GROUP_STOP(launcher)

/**
 * The launcher deck's state.
 */
LOG_GROUP_START(launcher)
/**
 * @brief 1: cocked, a BB chambered and no turn running, so a fire now shoots
 */
LOG_ADD(LOG_UINT8, ready, &ready)
/**
 * @brief 1: a BB is in the chamber
 */
LOG_ADD(LOG_UINT8, chambered, &chambered)
/**
 * @brief The hammer's trips since power-on: the shots fired
 */
LOG_ADD(LOG_UINT16, shots, &shots)
LOG_GROUP_STOP(launcher)
