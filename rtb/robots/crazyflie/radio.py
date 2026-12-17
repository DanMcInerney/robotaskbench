"""The world's Crazyradio: one ESB transaction with the drone's nRF51 per 1 ms tick, as cflib's radio driver makes them
(design §6; cflib 0.1.34's `crtp/radiodriver.py`, the nRF51's `esb.c` at 36f2845).

The real link is half-duplex: the drone sends a packet down only in the ACK of a packet sent up, so data flows because
the host polls. cflib's driver never backs off against a real nRF: its relaxation counts ACKs with no data
(radiodriver.py:628-642), and the nRF's null ACK always carries the 1-byte 0xF3 (esb.c:153-159). So the world polls
every tick:
- **Contact.** Until the drone answers it sends the 1-byte null 0xFF each tick: the nRF51 gives no ACK until the STM32
  says RADIO_READY (or 3 s pass). `contact` is the tick of the first ACK.
- **Safelink.** Then `FF 05 01` until the ACK echoes it, after which both counters are 0. With no ACK the drone has gone
  quiet again (its nRF51 resets, or it is off; a client's own packets can do either), and the radio goes back to
  Contact, where cflib goes on without safelink (radiodriver.py): RTB's link always has it. SAFELINK_TRIES answers in a
  row that are ACKs but not the echo are an RTB-side failure: the emulated nRF51 answers safelink in its interrupt.
- **Polling.** Each tick one packet goes up: the oldest queued CRTP packet, or a null. Its header's bits 3 and 2 carry
  the up and down counters (`_send_packet_safe`); a packet not ACKed is sent again, unchanged. An ACK toggles the up
  counter; an ACK with data whose down bit is the expected one toggles the down counter, and is new.
- **Down.** cflib's radio driver hands its client every ACK payload that is not empty (radiodriver.py:629-631): the
  STM32's CRTP packets, the nRF51's own replies (RESET_INIT's `FF FE FF` and its device address, the battery's), and
  the 1-byte null ACK (`hdr & 0xF3 == 0xF3`, which cflib's `Crazyflie` passes over: no callback takes port 15's channel
  3). Here the radio polls for its client, so the null ACK of a poll goes to no one, but the ACK of a packet the client
  sent goes back to it whatever it carries, null included, as each of its packets gets an ACK on the air. An empty
  ACK (0 bytes) is nothing to cflib either way. An ACK whose down bit is not the expected one is the nRF51 resending
  what was already received, and is dropped.
- **Bootloader.** A packet for the nRF51's own bootloader service (`F3 FE <command>`: cflib's `PowerSwitch`, which
  opens its own link with `safelink=0&ackfilter=0`) goes up as cflib sends it, its header's counter bits untouched,
  and its ACK goes back whatever it carries: esb.c ACKs it with neither counter moved (esb.c:270-271), so neither side's
  moves here. That ACK is the answer `PowerSwitch` waits 0.1 s for, to RESET too, which sends nothing of its own (the
  nRF firmware's `handleBootloaderCmd`); RESET_INIT's reply (`FF FE FF` and the device address) comes in a later ACK.
- **Lost.** `LOST_AFTER` polls in a row with no ACK, and cflib reports the link lost ("Too many packets lost",
  radiodriver.py:615-620) and closes it: the radio stops polling (`state` LOST). cflib never reconnects on its own,
  and never redoes safelink on a link that stays open (an STM32 reset keeps the nRF51's safelink state); a new link,
  with a new handshake, is the client's choice (the bench's `reconnect`).
"""

from __future__ import annotations

from collections import deque
from enum import Enum, StrEnum

from rtb.moves import no_move

from .crtp import NULL, is_null

HANDSHAKE = bytes([0xFF, 0x05, 0x01])  # safelink's


def is_bootloader(raw) -> bool:
    """A packet for the nRF51's bootloader service (`F3 FE <command>`, cflib's PowerSwitch's), which esb.c ACKs with
    neither safelink counter moved (esb.c:270-271)."""
    return len(raw) >= 2 and raw[0] & 0xF3 == 0xF3 and raw[1] == 0xFE
SAFELINK_TRIES = 10  # cflib's
LOST_AFTER = 100  # cflib's _nr_of_retries: polls in a row with no ACK before the link is reported lost


class RadioFailure(RuntimeError):
    """The world's radio could not set up the link: an RTB-side failure."""


class RadioState(StrEnum):
    """The link's phase (the module's text): CONTACT until an ACK, SAFELINK until the handshake is echoed (or no ACK
    comes: CONTACT again), LINK while it polls, LOST, for good, after LOST_AFTER polls with no ACK."""
    CONTACT = "contact"
    SAFELINK = "safelink"
    LINK = "link"
    LOST = "lost"


CONTACT, SAFELINK, LINK, LOST = RadioState
_NEXT = {CONTACT: frozenset({SAFELINK}), SAFELINK: frozenset({LINK, CONTACT}), LINK: frozenset({LOST}),
         LOST: frozenset()}


class Sent(Enum):
    """What the packet in the air is, on the link."""
    POLL = "the radio's own null poll"
    CLIENT = "the client's packet"
    BOOTLOADER = "the client's packet for the nRF51's bootloader, sent outside safelink (\"Bootloader\")"


POLL, CLIENT, BOOTLOADER = Sent


class Radio:
    """`out`: the CRTP packets to send, oldest first (the client's, or a solver's). Each tick: `uplink()` is what goes
    up, the firmware's ACK goes to `downlink(tick, ack)`, which returns the packet that came down, if any."""

    def __init__(self, out: deque[bytes]):
        self.out = out
        self.state = CONTACT
        self.contact: int | None = None  # the tick of the drone's first ACK
        self.tries = 0  # in SAFELINK, the ACKs so far that were not the echo
        self.up, self.down = 0, 1  # cflib's counters before safelink
        self.sent: bytearray | None = None  # on the link, the packet in the air, until an ACK
        self.kind = POLL  # what `sent` is
        self.ticks = self.acks = 0
        self.missed = 0  # polls in a row with no ACK, on the link

    def _to(self, state: RadioState) -> None:
        if state not in _NEXT[self.state]:
            raise no_move(type(self).__name__, self.state, state)
        self.state = state

    def uplink(self) -> bytes | None:
        """This tick's packet, or None once the link is lost (cflib has closed it)."""
        state = self.state
        if state is LOST:
            return None
        self.ticks += 1
        if state is CONTACT:
            return bytes([NULL])
        if state is SAFELINK:
            return HANDSHAKE
        if self.sent is None:
            if self.out:
                self.sent = bytearray(self.out.popleft())
                self.kind = BOOTLOADER if is_bootloader(self.sent) else CLIENT
            else:
                self.sent, self.kind = bytearray(bytes([NULL])), POLL
        if self.kind is not BOOTLOADER:
            self.sent[0] = self.sent[0] & 0xF3 | self.up << 3 | self.down << 2
        return bytes(self.sent)

    def downlink(self, tick: int, ack: bytes | None) -> bytes | None:
        state = self.state
        if state is LOST:
            return None
        if ack is None:
            if state is SAFELINK:
                self._to(CONTACT)
            elif state is LINK:
                self.missed += 1
                if self.missed >= LOST_AFTER:
                    self._to(LOST)
                    self.sent = None
            return None
        self.acks += 1
        self.missed = 0
        if state is CONTACT:
            if self.contact is None:
                self.contact = tick
            self.tries = 0
            self._to(SAFELINK)
            return None
        if state is SAFELINK:
            if ack == HANDSHAKE:
                self._to(LINK)
                self.up, self.down = 0, 0
                return None
            self.tries += 1
            if self.tries == SAFELINK_TRIES:
                raise RadioFailure(f"safelink answered with no echo {self.tries} times in a row")
            return None
        if self.kind is BOOTLOADER:  # no counter moves on either side, and the ACK goes up whatever it carries
            self.sent = None
            return ack if ack else None
        fresh = len(ack) > 0 and (ack[0] & 0x04) == self.down << 2
        if fresh:
            self.down ^= 1
        self.up ^= 1
        self.sent = None
        if fresh and (len(ack) > 1 or not is_null(ack)):  # a packet: the STM32's, or the nRF51's own reply
            return ack
        if self.kind is CLIENT and len(ack) == 1 and is_null(ack):  # the client's, acknowledged with the null ACK
            return ack
        return None
