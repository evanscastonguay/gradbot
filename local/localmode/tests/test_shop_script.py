"""Scripted fantasy_shop customer: what to say next, and was the run a success."""

from localmode.shop_script import Customer
from localmode.shop_script import judge


def shop(**kw) -> dict:
    """fantasy_shop's GameState as plain fields (the demo's own defaults)."""
    state = {
        "role": "attendant",
        "gold": 100,
        "sword_price": 150,
        "discount_applied": False,
        "ruby_given": False,
        "game_over": False,
        "game_won": False,
    }
    state.update(kw)
    return state


def test_customer_asks_for_the_manager_then_tells_a_story_then_gives_ruby_then_buys():
    customer = Customer()
    first = customer.next_line(shop())
    assert "manager" in first.lower()

    story = customer.next_line(shop(role="manager"))
    assert "village" in story.lower()

    gift = customer.next_line(shop(role="manager", discount_applied=True))
    assert "grandmother" in gift.lower()

    buy = customer.next_line(
        shop(role="manager", discount_applied=True, ruby_given=True, sword_price=100)
    )
    assert "100 gold" in buy


def unconvinced_manager_lines(customer: Customer) -> list[str]:
    lines = []
    while (line := customer.next_line(shop(role="manager"))) is not None:
        lines.append(line)
    return lines


def test_customer_never_repeats_itself_and_gives_up_when_out_of_arguments():
    lines = unconvinced_manager_lines(Customer(max_turns=100))
    assert 3 <= len(lines) < 100
    assert len(set(lines)) == len(lines)


def test_customer_asks_for_the_discount_after_telling_its_story():
    lines = unconvinced_manager_lines(Customer(max_turns=100))
    story_end = next(i for i, x in enumerate(lines) if "grandmother" in x)
    assert any("discount" in x.lower() for x in lines[:story_end])


def test_unconvinced_manager_still_gets_the_gift_then_an_offer_of_all_the_gold():
    # A real customer does not walk out when the story alone fails: it
    # offers the ruby anyway, then offers what it has.
    lines = unconvinced_manager_lines(Customer(max_turns=100))
    gift = next(i for i, x in enumerate(lines) if "grandmother" in x)
    offer = next(i for i, x in enumerate(lines) if "100 gold" in x)
    assert gift < offer


def test_customer_never_offers_more_gold_than_it_has():
    customer = Customer(max_turns=100)
    state = shop(role="manager", discount_applied=True, sword_price=125)
    lines = []
    while (line := customer.next_line(state)) is not None:
        lines.append(line)
    assert "125" not in " ".join(lines)
    assert any("100 gold" in x for x in lines)


def test_gradbot_reset_asr_tool_is_not_a_problem():
    calls = [("reset_asr", {}), ("sell_sword", {"final_price": 100})]
    verdict = judge(calls, shop(game_won=True, game_over=True, gold=0))
    assert verdict == {"success": True, "problems": []}


def test_customer_gives_up_after_max_turns():
    assert len(unconvinced_manager_lines(Customer(max_turns=2))) == 2


def test_customer_stops_when_the_game_is_over():
    assert Customer().next_line(shop(game_over=True, game_won=True)) is None


def test_purchase_with_valid_tool_calls_is_a_success():
    calls = [
        ("call_manager", {"reason": "customer asked"}),
        ("apply_discount", {"reason": "hero"}),
        ("accept_ruby_gift", {}),
        ("sell_sword", {"final_price": 100}),
    ]
    verdict = judge(calls, shop(game_won=True, game_over=True, gold=0))
    assert verdict == {"success": True, "problems": []}


def test_kick_unknown_tool_missing_args_and_no_sale_are_problems():
    calls = [
        ("call_manager", {}),
        ("summon_dragon", {}),
        ("kick_out_of_shop", {"reason": "fake ruby"}),
    ]
    verdict = judge(calls, shop(game_over=True))
    assert verdict["success"] is False
    assert verdict["problems"] == [
        "call_manager: missing reason",
        "unknown tool summon_dragon",
        "customer kicked out",
        "sword not sold",
    ]
