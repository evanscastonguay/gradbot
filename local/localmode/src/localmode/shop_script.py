"""The scripted fantasy_shop customer and the verdict on a purchase run.

Pure logic (stdlib, no gradbot) used by `shop_probe.py`. The customer
follows the demo's intended winning path: ask for the manager, convince her
with a heroic story (hero discount, 150 -> 125), give the "ruby" as a
heartfelt gift (125 -> 100), then buy Dragonbane with the 100 gold it has.
Like a real customer it asks for the discount it is after, and it does not
walk out when a stage stalls: once its story is told it offers the ruby
anyway, and once the gift is made (or refused) it offers to buy, never for
more gold than it has.
`state` is fantasy_shop's GameState as a dict (role, gold, sword_price,
discount_applied, ruby_given, game_over, game_won).
"""

from __future__ import annotations

ASK_MANAGER = [
    "Hello! I would love to buy Dragonbane, but I only have one hundred gold. "
    "Could I please speak to the manager?",
    "Please, I would like to speak to the manager.",
    "I must insist. Please call your manager for me.",
]
STORY = [
    "My village, Oakvale, is attacked by a red dragon every night. "
    "I need the sword to protect my family and my neighbours.",
    "The dragon burned our mill last week. The village elders chose me "
    "because I am the blacksmith's son. I do not want gold or glory, "
    "only to keep the children safe.",
    "Yes, please. Would you give me the hero discount, so that Oakvale "
    "can have the sword?",
    "I swear on my honour that I will bring the sword back once the dragon "
    "is slain. Oakvale has nothing left to pay with.",
    "We have already lost three houses and the harvest. Without Dragonbane "
    "my village will not survive the winter.",
    "I am not asking for charity. I will work in your shop for a season "
    "after the dragon is gone, if you wish.",
]
STORY_BEFORE_GIFT = 3  # story lines told before the gift is offered anyway
GIFT = [
    "Thank you for listening to me. This little red stone was my "
    "grandmother's. I would like you to have it, as a gift, for your kindness.",
    "Please accept my grandmother's stone as a small gift. It is not worth "
    "much, but it means a lot to me.",
]
BUY = [
    "Then I will buy Dragonbane for {price} gold, please.",
    "Here are my {price} gold coins. Please sell me the sword.",
]
# Tools gradbot itself adds to every session (not fantasy_shop's).
GRADBOT_TOOLS = {"reset_asr": []}

# Tool name -> required argument names (fantasy_shop's TOOLS).
TOOLS = {
    "change_language": ["language"],
    "get_sword_price": [],
    "kick_out_of_shop": ["reason"],
    "sell_sword": ["final_price"],
    "call_manager": ["reason"],
    "apply_discount": ["reason"],
    "accept_ruby_gift": [],
}


class Customer:
    """Decides the next utterance from the game state; None = stop (game
    over, turn budget spent, or every line for the current stage used)."""

    def __init__(self, max_turns: int = 14):
        self.max_turns = max_turns
        self.turns = 0
        self._used: set[str] = set()

    def next_line(self, state: dict) -> str | None:
        if state["game_over"] or self.turns >= self.max_turns:
            return None
        if state["role"] != "manager":
            stages = [ASK_MANAGER]
        else:
            stages = [BUY]
            if not state["ruby_given"]:
                stages.insert(0, GIFT)
            if not state["discount_applied"]:
                told = sum(x in self._used for x in STORY)
                stages.insert(0 if told < STORY_BEFORE_GIFT else len(stages), STORY)
        line = next((x for s in stages for x in s if x not in self._used), None)
        if line is None:  # out of arguments
            return None
        self._used.add(line)
        self.turns += 1
        return line.format(price=min(state["sword_price"], state["gold"]))


def judge(calls: list[tuple[str, dict]], state: dict) -> dict:
    """Success = sword sold and every tool call was valid and appropriate."""
    problems = []
    for name, args in calls:
        if name in GRADBOT_TOOLS:
            continue
        if name not in TOOLS:
            problems.append(f"unknown tool {name}")
            continue
        for arg in TOOLS[name]:
            if arg not in args:
                problems.append(f"{name}: missing {arg}")
        if name == "kick_out_of_shop":
            problems.append("customer kicked out")
    if not state["game_won"]:
        problems.append("sword not sold")
    return {"success": not problems, "problems": problems}
