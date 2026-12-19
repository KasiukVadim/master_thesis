"""Pure prompt builder and parser. No access to ALFWorld files or hidden state."""

import re
from string import ascii_uppercase, ascii_lowercase, digits

SYSTEM = """You act in a household text game. Complete the given task in as few steps as possible.
Choose exactly one command from the current menu. Copy it verbatim, with no explanation.
Explore likely places to find objects. Go to a container before opening it. Take the requested object before processing or placing it. To heat, cool or clean a held object, visit a microwave, fridge or sink respectively. For two objects transfer one at a time. Avoid repeating actions that made no progress."""


class Agent:
    def __init__(self, initial, method, history_length):
        self.initial = initial
        self.method = method
        self.history_length = history_length
        self.history = []
        self.visits = {}
        self.state = initial

    def menu(self):
        full = self.state["allowed"]
        key = self.state["observation"], tuple(full)
        past = self.visits.setdefault(key, set())
        menu = [x for x in full if x not in past] if self.method == "avoid_repeat" else full
        return menu or full, past

    def parse(self, answer):
        cleaned = re.sub(r"^(?:action\s*:|>)\s*", "", answer.strip().lower()).strip(" `'\".")
        menu, past = self.menu()
        selected = next((a for a in menu if a.lower() == cleaned), None)
        return selected, selected in past, len(self.state["allowed"]) - len(menu)

    def advance(self, command, state):
        if command is None:
            self.history.append(
                ("[invalid]", "Invalid command. Copy one available command exactly.")
            )
            return
        self.menu()[1].add(command)
        self.state = state
        self.history.append((command, state["observation"]))


STRATEGY = """
Work backwards from the goal. First locate the requested object, then take it, then process it if needed, then bring it to the destination. Prefer nearby task actions over travel. Open a closed receptacle when searching it. Use 'move' to place a held object. Use a lamp while holding the requested item. After the first delivery in a two-object task, seek another instance. Never drop an object you still need."""
ALPHABET = (
    ascii_uppercase + ascii_lowercase + digits + "".join(chr(i) for i in range(0x4E00, 0x5000))
)


def labels(tokenizer):
    values = {}
    for c in ALPHABET:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1 and tokenizer.decode(ids) == c:
            values[c] = ids[0]
    assert len(set(values.values())) == len(values) >= 100
    return values


def public(state):
    return dict(observation=state[0], allowed=state[1], won=state[2])


class Variant(Agent):
    def __init__(self, state, mask, alphabet):
        assert 0 <= mask < 256
        super().__init__(
            public(state), "avoid_repeat" if mask & 1 else "baseline", 2 if mask & 16 else 5
        )
        self.mask = mask
        self.alphabet = alphabet

    def menu(self):
        menu, past = super().menu()
        if self.mask & 128:
            menu = [a for a in menu if a not in ("help", "inventory", "look")] or menu
        if self.mask & 32:
            # Move actionable local commands ahead of navigation, retain stable order.
            menu = sorted(
                menu,
                key=lambda a: 2
                if a in ("help", "inventory", "look")
                else int(a.startswith("go to ")),
            )
        return menu, past

    def messages(self):
        menu, _ = self.menu()
        history = "".join(f"\n> {a}\n{o}" for a, o in self.history[-self.history_length :])
        system = SYSTEM
        context = self.initial["observation"]
        if self.mask & 4 and self.history:
            places = list(dict.fromkeys(a[6:] for a, _ in self.history if a.startswith("go to ")))
            work = [a for a, _ in self.history if not a.startswith("go to ") and a != "[invalid]"]
            context += "\nVisited locations: " + (", ".join(places) or "(none)")
            context += "\nRecent non-travel actions: " + (" | ".join(work[-12:]) or "(none)")
        if self.mask & 8:
            system += STRATEGY
        cue = "Next command:"
        if self.mask & 2:
            assert len(menu) <= len(self.alphabet)
            system = system.replace(
                "Copy it verbatim, with no explanation.",
                "Reply only with its single case-sensitive label.",
            )
            menu = [f"{c}: {a}" for c, a in zip(self.alphabet, menu)]
            cue = "Next label:"
        context += history + "\nAvailable commands:\n" + "\n".join(menu)
        if self.mask & 64:
            goal = self.initial["observation"].strip().splitlines()[-1]
            context += "\nRemember the goal: " + goal
        context += "\n" + cue
        return [dict(role="system", content=system), dict(role="user", content=context)]

    def decide(self, raw):
        if not self.mask & 2:
            return self.parse(raw)
        menu, past = self.menu()
        assert len(raw) == 1 and raw in self.alphabet[: len(menu)]
        command = menu[self.alphabet.index(raw)]
        return command, command in past, len(self.state["allowed"]) - len(menu)
