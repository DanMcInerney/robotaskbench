/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The launcher deck's pins: a CO2 BB launcher an owner built on Bitcraze's
 * prototyping deck, fitted when the exchange header's decks has RTB_DECK_LAUNCHER. Its mechanism (the cam, the hammer,
 * the feed spring, the tank and the magazine) is the world's (rtb/kits/crazyflie_launcher.py); here are only the three
 * deck pins its owner wired it to, as the firmware sees them:
 * - IO1 (PB8), an output: a MOSFET that runs the cam's gearmotor from VCOM while the pin is high. Watched: DONE(n)'s
 *   launcher is 1 if the firmware drove it high at any time in tick n, so a pulse shorter than a tick still turns the
 *   cam;
 * - IO2 (PB5), an input: high while the hammer is cocked (GO's RTB_LAUNCHER_COCKED);
 * - IO4 (PC12), an input: high while a BB is in the chamber (GO's RTB_LAUNCHER_CHAMBERED).
 * The switches are driven every tick from GO, so their pins never float. Without the deck nothing is driven or
 * watched and DONE's launcher stays 0. The pins are on the deck connector's 3 V supply, which the STM32's rail feeds, so
 * the deck powers on with the rail. */
#include "models.h"
#include "rtb_gpio.h"

#define MOTOR_PORT RTB_PB
#define MOTOR_PIN 8
#define COCKED_PORT RTB_PB
#define COCKED_PIN 5
#define CHAMBERED_PORT RTB_PC
#define CHAMBERED_PIN 12

static struct {
    int fitted;
    int motor;      /* IO1's level as the firmware last drove it */
    rtb_done *done; /* the DONE this tick builds */
} deck;

static void motor_changed(int port, int pin, int level, void *arg)
{
    (void)port, (void)pin, (void)arg;
    deck.motor = level;
    if (level && deck.done != NULL)
        deck.done->launcher = 1;
}

void rtb_launcher_power_on(int fitted)
{
    deck.fitted = fitted;
    deck.motor = 0;
    deck.done = NULL;
    if (fitted)
        rtb_gpio_watch(MOTOR_PORT, MOTOR_PIN, motor_changed, NULL);
}

void rtb_launcher_tick(const rtb_go *go, rtb_done *done)
{
    if (!deck.fitted)
        return;
    deck.done = done;
    done->launcher = (uint32_t)deck.motor;
    rtb_gpio_drive(COCKED_PORT, COCKED_PIN, (go->launcher & RTB_LAUNCHER_COCKED) ? 1 : 0);
    rtb_gpio_drive(CHAMBERED_PORT, CHAMBERED_PIN, (go->launcher & RTB_LAUNCHER_CHAMBERED) ? 1 : 0);
}
