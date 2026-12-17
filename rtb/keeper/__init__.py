"""The keeper: the one owner of a machine's state.

One long-lived container on each machine, started by whoever first needs it and stopping when it has been idle. It
holds the machine's state in memory, and everything that needs to know or change that state asks it:

- **Room** (room.py, target.py, kinds.py): a trial starts when what the trials on the machine were measured to use,
  and what its kind was measured to use, fit. Nobody sets a count. The gate's verdicts move the share of the machine
  that trials may fill, and a kind never seen is counted at the most it could use until its first trial is measured.
- **Placing** (placing.py): every world's processes on cores that nothing else of a trial runs on, the fastest the
  machine has; nothing of a trial on a CPU that takes a GPU's interrupts; the rest by weight.
- **Measuring** (measuring.py): one sampler for every container of every trial, one stall canary for the machine,
  the machine's own load and memory, each second, written into each trial's own folder as it runs.
- **Cleaning** (cleaning.py): what a trial made is removed by its label, a few trials at a time; so is what an owner
  that went left behind.

Who asks is a trial's owner, over a line of its own (wire.py, client.py): the line is the owner's life, and a trial
whose line closes is removed. A keeper that dies stops no trial: nothing a running trial needs passes through it, and
the next keeper finds what runs by its labels.

A keeper is a tree's: its image is the tree's own, so two checkouts on one machine each have their keeper, and each
counts the other's trials as other programs' load, which is how they share the machine.

`engine.py` is the keeper's one door to Docker. Nothing under this package imports rtb/bench or a kit: a keeper knows
nothing of tasks or scores.
"""
