"""The keeper: one long-lived container that owns a machine's state. Whoever first needs it starts it; idle, it stops.

- **Room** (room.py, target.py, kinds.py): a trial starts when what trials of its kind were measured to use fits.
- **Placing** (placing.py): the worlds alone on the fastest cores, and nothing on a CPU that takes a GPU's interrupts.
- **Measuring** (measuring.py): each trial's containers and the machine, each second, into the trial's own folder.
- **Cleaning** (cleaning.py): what a trial made is removed by its label, whether it ended or its owner went.

A trial's owner holds a line to it (wire.py, client.py); when the line closes, the trial is removed. A running trial
needs nothing of the keeper: if it dies, the next one finds what runs by its labels. Each checkout has its own keeper,
and counts another's trials as other programs' load. A keeper knows nothing of tasks or scores."""
