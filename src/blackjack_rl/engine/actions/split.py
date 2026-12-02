from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blackjack_rl.engine.base import BlackjackEngine, Hand, Rules


def hand_is_splittable(engine: BlackjackEngine, hand: Hand) -> bool:
    left, right = hand.cards
    if left == right:
        return True
    if engine.rules.split_on_same_value:
        return engine.card_value(left) == engine.card_value(right)
    return False


def can_split(hand: Hand, rules: Rules, num_hands: int = 1) -> bool:
    if not rules.allow_split:
        return False
    if hand.finished or hand.surrendered or hand.busted:
        return False
    if len(hand.cards) != 2:
        return False
    if hand.took_action:
        return False
    if hand.split_from_aces and not rules.resplit_aces:
        return False
    # max_splits caps the total number of splits in a round.
    # Each split adds one hand.
    # Allow another split only if the resulting hand count stays within max_splits + 1.
    if num_hands > rules.max_splits:
        return False
    return True


def apply_split(engine: BlackjackEngine) -> None:
    hand = engine.active_hand()
    if not can_split(hand, engine.rules, len(engine.state.hands)):
        raise ValueError("split is not allowed")
    if not hand_is_splittable(engine, hand):
        raise ValueError("hand is not splittable")
    left_rank, right_rank = hand.cards
    split_from_aces = left_rank == 1 and right_rank == 1
    next_split_count = hand.split_count + 1
    ancestor_hand_ids = hand.ancestor_hand_ids + (hand.hand_id,)

    left_hand = hand.__class__(
        cards=[left_rank, engine.draw_rank()],
        bet=hand.bet,
        hand_id=engine._allocate_hand_id(),
        parent_hand_id=hand.hand_id,
        ancestor_hand_ids=ancestor_hand_ids,
        is_split_hand=True,
        split_from_aces=split_from_aces,
        split_count=next_split_count,
    )
    right_hand = hand.__class__(
        cards=[right_rank, engine.draw_rank()],
        bet=hand.bet,
        hand_id=engine._allocate_hand_id(),
        parent_hand_id=hand.hand_id,
        ancestor_hand_ids=ancestor_hand_ids,
        is_split_hand=True,
        split_from_aces=split_from_aces,
        split_count=next_split_count,
    )

    hands = engine.state.hands
    idx = engine.state.active_index
    hands[idx] = left_hand
    hands.insert(idx + 1, right_hand)

    if split_from_aces and not engine.rules.hit_split_aces:
        # Split aces normally receive one card each and stand.
        # If resplitting aces is enabled and another split is legal,
        # keep the new pair of aces active so the player can choose whether to split it again.
        for new_hand in (left_hand, right_hand):
            resplittable = can_split(
                new_hand, engine.rules, len(hands)
            ) and hand_is_splittable(engine, new_hand)
            if not resplittable:
                new_hand.stood = True
                new_hand.finished = True
        engine._advance_turn_or_resolve()
