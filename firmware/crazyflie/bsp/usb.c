/* SPDX-License-Identifier: GPL-3.0-or-later
 *
 * In place of 2026.08's src/hal/src/usb.c, usb_bsp.c and usbd_desc.c and ST's USB OTG and device libraries: the
 * same API (usb.h) as a cable that is never plugged in. usblink.c stays Bitcraze's; comm.c
 * selects the radio link (comm.c:59), so nothing sends over USB in an episode.
 *
 * - usbInit: the USB core comes up and waits for a host that never enumerates it.
 * - usbSendData: nothing drains the IN endpoint without a host, so a packet never leaves: false (the real driver
 *   queues a few and then times out after 100 ms per call; no episode reaches it).
 * - usbResumeRx: no OUT packets arrive. */
#include <stdbool.h>
#include <stddef.h>

#include "usb.h"

static bool isInit;

void usbInit(void) { isInit = true; }
bool usbTest(void) { return isInit; }
struct crtpLinkOperations *usbGetLink() { return NULL; }
void usbResumeRx(void) {}

bool usbSendData(USBPacket *pkt)
{
    (void)pkt;
    return false;
}
