from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral, Real
from random import Random

from blackjack_rl.engine.actions.double import apply_double, can_double
from blackjack_rl.engine.actions.insurance import (
    can_offer_insurance,
    place_insurance,
    resolve_insurance,
)
from blackjack_rl.engine.actions.split import apply_split, can_split, hand_is_splittable
from blackjack_rl.engine.actions.surrender import apply_surrender, can_surrender

RANKS = list(range(1, 14))
RANK_LABELS = {
    1: "A",
    11: "J",
    12: "Q",
    13: "K",
}


@dataclass
class Rules:
    blackjack_payout: float = 1.5
    dealer_hits_soft_17: bool = False
    allow_double: bool = True
    allow_double_after_split: bool = True
    allow_split: bool = True
    # Inactive study extensions require an explicit opt-in.
    allow_insurance: bool = False
    allow_surrender: bool = False
    late_surrender: bool = False
    max_splits: int = 3
    resplit_aces: bool = False
    hit_split_aces: bool = False
    split_on_same_value: bool = True
    peek_for_blackjack: bool = True

    # Without a dealer peek, charge at most one original wager across hands that lose to a dealer natural.
    # Return added double/split wagers on those hands.
    # Bets already lost by busting remain lost.
    # Ignored with peeking.
    original_bets_only: bool = True


@dataclass
class Hand:
    cards: list[int]
    bet: int
    hand_id: int = 0
    parent_hand_id: int | None = None
    ancestor_hand_ids: tuple[int, ...] = ()
    is_split_hand: bool = False
    split_from_aces: bool = False
    doubled: bool = False
    surrendered: bool = False
    stood: bool = False
    busted: bool = False
    finished: bool = False
    took_action: bool = False
    split_count: int = 0


@dataclass
class RoundResult:
    dealer_cards: list[int]
    player_hands: list[Hand]
    hand_payouts: list[float]
    insurance_payout: float
    total_payout: float
    outcome_labels: list[str]


@dataclass
class RoundState:
    hands: list[Hand] = field(default_factory=list)
    dealer_cards: list[int] = field(default_factory=list)
    active_index: int = 0
    base_bet: int = 0
    insurance_bet: float = 0.0
    insurance_taken: bool = False
    insurance_resolved: bool = False
    round_over: bool = False
    result: RoundResult | None = None
    next_hand_id: int = 1


class BlackjackEngine:
    def __init__(self, rules: Rules | None = None, seed: int | None = None):
        self.rules = rules or Rules()
        self.rng = Random(seed)

        # Scripted cards support deterministic tests.
        # Otherwise, draw_rank() samples cards using the engine random generator.
        self._scripted_draws: list[int] = []

        self.state = RoundState()

    def reset_seed(self, seed: int | None) -> None:
        self.rng.seed(seed)

    def _normalize_bet(self, bet: object) -> int:
        if isinstance(bet, bool):
            raise ValueError("bet must be a positive integer")
        if isinstance(bet, Integral):
            normalized = int(bet)
        elif isinstance(bet, Real) and float(bet).is_integer():
            normalized = int(float(bet))
        else:
            raise ValueError("bet must be a positive integer")

        if normalized <= 0:
            raise ValueError("bet must be a positive integer")

        return normalized

    def draw_rank(self) -> int:
        if self._scripted_draws:
            return self._scripted_draws.pop(0)
        return self.rng.choice(RANKS)

    def _validate_scripted_cards(
        self,
        cards: list[int],
        name: str,
        expected_len: int | None = None,
    ) -> list[int]:
        cards = list(cards)

        if expected_len is not None and len(cards) != expected_len:
            raise ValueError(f"{name} must contain exactly {expected_len} cards")

        if any(card not in RANKS for card in cards):
            raise ValueError(f"{name} contains an invalid rank")

        return cards

    def new_round(
        self,
        bet: int = 1,
        player_cards: list[int] | None = None,
        dealer_cards: list[int] | None = None,
        future_cards: list[int] | None = None,
    ) -> dict[str, object]:
        """Start a new round.

        Normal usage:
            engine.new_round(bet=1)

        Deterministic test usage:
            engine.new_round(
                bet=10,
                player_cards=[10, 8],
                dealer_cards=[10, 6],
                future_cards=[8],
            )

        The deterministic arguments are intentionally optional so the
        same engine can support both normal random play
        and unit-test scenarios.
        """
        bet = self._normalize_bet(bet)

        # Clear any leftover scripted cards from a prior round.
        self._scripted_draws = []

        player_cards = (
            self._validate_scripted_cards(player_cards, "player_cards", expected_len=2)
            if player_cards is not None
            else [self.draw_rank(), self.draw_rank()]
        )

        dealer_cards = (
            self._validate_scripted_cards(dealer_cards, "dealer_cards", expected_len=2)
            if dealer_cards is not None
            else [self.draw_rank(), self.draw_rank()]
        )

        if future_cards is not None:
            self._scripted_draws = self._validate_scripted_cards(
                future_cards, "future_cards"
            )

        hand = Hand(cards=player_cards, bet=bet, hand_id=0)
        self.state = RoundState(
            hands=[hand],
            dealer_cards=dealer_cards,
            base_bet=bet,
            next_hand_id=1,
        )

        # When insurance is enabled and the dealer shows an ace,
        # allow that decision before resolving either natural, even in a game without a dealer peek.
        if (
            self.rules.allow_insurance
            and self.dealer_upcard_value() == 1
        ):
            return self.snapshot()

        # Dealer blackjack with A/10 upcard resolves immediately in peek games.
        if self.rules.peek_for_blackjack and self.dealer_upcard_value() in {1, 10}:
            if self.is_blackjack(self.state.dealer_cards):
                self._finish_due_to_dealer_blackjack()
                return self.snapshot()

        # Player natural blackjack resolves immediately unless dealer also has blackjack.
        if self.is_blackjack(player_cards):
            if self.is_blackjack(self.state.dealer_cards):
                self._finish_due_to_dealer_blackjack()
            else:
                self._finish_due_to_player_blackjack()

        return self.snapshot()

    def rank_label(self, rank: int) -> str:
        return RANK_LABELS.get(rank, str(rank))

    def card_value(self, rank: int) -> int:
        if rank == 1:
            return 1
        if rank >= 10:
            return 10
        return rank

    def hand_value(self, cards: list[int]) -> tuple[int, bool]:
        total = sum(self.card_value(card) for card in cards)
        usable_ace = 1 in cards and total + 10 <= 21

        if usable_ace:
            return total + 10, True

        return total, False

    def hand_total(self, cards: list[int]) -> int:
        return self.hand_value(cards)[0]


    def is_blackjack(self, cards: list[int]) -> bool:
        return len(cards) == 2 and self.hand_total(cards) == 21

    def is_bust(self, cards: list[int]) -> bool:
        return self.hand_total(cards) > 21

    def dealer_upcard(self) -> int:
        return self.state.dealer_cards[0]

    def dealer_upcard_value(self) -> int:
        return self.card_value(self.dealer_upcard())

    def dealer_should_hit(self) -> bool:
        total, soft = self.hand_value(self.state.dealer_cards)

        if total < 17:
            return True

        if total == 17 and soft and self.rules.dealer_hits_soft_17:
            return True

        return False

    def active_hand(self) -> Hand:
        return self.state.hands[self.state.active_index]

    def _allocate_hand_id(self) -> int:
        """Return a round-local stable id for a newly created split hand."""
        hand_id = self.state.next_hand_id
        self.state.next_hand_id += 1
        return hand_id

    def current_actions(self) -> list[str]:
        if self.state.round_over:
            return []

        if self.insurance_available():
            return []

        actions = ["hit", "stand"]
        hand = self.active_hand()

        if hand.split_from_aces and not self.rules.hit_split_aces:
            # Split aces receive one card and cannot be hit; only stand or resplit.
            actions = ["stand"]

        if can_double(hand, self.rules):
            actions.append("double")

        if can_split(hand, self.rules, len(self.state.hands)) and hand_is_splittable(
            self, hand
        ):
            actions.append("split")

        if can_surrender(hand, self.rules):
            actions.append("surrender")

        return actions

    def insurance_available(self) -> bool:
        return can_offer_insurance(self)

    def take_insurance(self, take: bool) -> dict[str, object]:
        if not self.insurance_available():
            raise ValueError("insurance is not available")

        place_insurance(self, take)

        if self.rules.peek_for_blackjack and self.is_blackjack(self.state.dealer_cards):
            self._finish_due_to_dealer_blackjack()
        elif self.is_blackjack(self.state.hands[0].cards):
            if self.is_blackjack(self.state.dealer_cards):
                self._finish_due_to_dealer_blackjack()
            else:
                self._finish_due_to_player_blackjack()

        return self.snapshot()

    def step(self, action: str) -> dict[str, object]:
        if self.state.round_over:
            raise ValueError("round is already over")

        action = action.strip().lower()

        if action not in self.current_actions():
            raise ValueError(f"illegal action: {action}")

        hand = self.active_hand()

        if action == "hit":
            self._hit_active_hand()
        elif action == "stand":
            hand.stood = True
            hand.finished = True
            hand.took_action = True
            self._advance_turn_or_resolve()
        elif action == "double":
            apply_double(self, hand)
            self._advance_turn_or_resolve()
        elif action == "split":
            apply_split(self)
        elif action == "surrender":
            apply_surrender(hand)
            self._advance_turn_or_resolve()

        return self.snapshot()

    def _hit_active_hand(self) -> None:
        hand = self.active_hand()
        hand.cards.append(self.draw_rank())
        hand.took_action = True

        if hand.split_from_aces and not self.rules.hit_split_aces:
            hand.stood = True
            hand.finished = True
            self._advance_turn_or_resolve()
            return

        if self.is_bust(hand.cards):
            hand.busted = True
            hand.finished = True
            self._advance_turn_or_resolve()

    def _advance_turn_or_resolve(self) -> None:
        while (
            self.state.active_index < len(self.state.hands)
            and self.state.hands[self.state.active_index].finished
        ):
            self.state.active_index += 1

        if self.state.active_index >= len(self.state.hands):
            self._resolve_round()

    def _resolve_round(self) -> None:
        if self.state.round_over:
            return

        insurance_payout = resolve_insurance(self)

        live_hands = [
            hand
            for hand in self.state.hands
            if not hand.busted and not hand.surrendered
        ]

        if live_hands:
            while self.dealer_should_hit():
                self.state.dealer_cards.append(self.draw_rank())

        dealer_total = self.hand_total(self.state.dealer_cards)
        dealer_bust = dealer_total > 21

        # A dealer natural is a two-card 21.
        # Peek games resolve it during the initial deal.
        # Games without a peek can reach this settlement step with a dealer natural.
        dealer_natural = self.is_blackjack(self.state.dealer_cards)

        payouts: list[float] = []
        labels: list[str] = []

        for hand in self.state.hands:
            payout, label = self._settle_hand(
                hand,
                dealer_total,
                dealer_bust,
                dealer_natural,
            )
            payouts.append(payout)
            labels.append(label)

        if dealer_natural and self.rules.original_bets_only:
            self._apply_original_bets_only(payouts, labels)

        total_payout = sum(payouts) + insurance_payout

        self.state.result = RoundResult(
            dealer_cards=list(self.state.dealer_cards),
            player_hands=self._clone_hands(),
            hand_payouts=payouts,
            insurance_payout=insurance_payout,
            total_payout=total_payout,
            outcome_labels=labels,
        )
        self.state.round_over = True

    def _apply_original_bets_only(
        self, payouts: list[float], labels: list[str]
    ) -> None:
        # Against a dealer natural, charge one original wager across the affected non-busted hands
        # and return their added split and double wagers.
        # Keep bust losses unchanged.
        # Assign the combined dealer-natural loss to the first affected hand
        # so the individual payouts sum to the round total.
        charged = False

        for idx, label in enumerate(labels):
            if label != "dealer_blackjack":
                continue

            if not charged:
                payouts[idx] = -float(self.state.base_bet)
                charged = True
            else:
                payouts[idx] = 0.0

    def _finish_due_to_player_blackjack(self) -> None:
        insurance_payout = resolve_insurance(self)
        hand = self.state.hands[0]
        payout = hand.bet * self.rules.blackjack_payout
        hand.finished = True

        self.state.result = RoundResult(
            dealer_cards=list(self.state.dealer_cards),
            player_hands=self._clone_hands(),
            hand_payouts=[payout],
            insurance_payout=insurance_payout,
            total_payout=payout + insurance_payout,
            outcome_labels=["blackjack"],
        )

        self.state.round_over = True

    def _finish_due_to_dealer_blackjack(self) -> None:
        insurance_payout = resolve_insurance(self)
        payouts: list[float] = []
        labels: list[str] = []

        for hand in self.state.hands:
            if self.is_blackjack(hand.cards):
                payouts.append(0.0)
                labels.append("push")
            else:
                payouts.append(-hand.bet)
                labels.append("dealer_blackjack")

            hand.finished = True

        self.state.result = RoundResult(
            dealer_cards=list(self.state.dealer_cards),
            player_hands=self._clone_hands(),
            hand_payouts=payouts,
            insurance_payout=insurance_payout,
            total_payout=sum(payouts) + insurance_payout,
            outcome_labels=labels,
        )
        self.state.round_over = True

    def _settle_hand(
        self,
        hand: Hand,
        dealer_total: int,
        dealer_bust: bool,
        dealer_natural: bool = False,
    ) -> tuple[float, str]:
        if hand.surrendered:
            # Late surrender is conditional on the dealer not having a natural.
            # Without a prior peek, settle that condition now.
            if dealer_natural:
                return -hand.bet, "dealer_blackjack"
            return -0.5 * hand.bet, "surrender"

        if hand.busted:
            return -hand.bet, "bust"

        player_natural = self.is_blackjack(hand.cards) and not hand.is_split_hand

        if dealer_natural:
            if player_natural:
                return 0.0, "push"
            return -hand.bet, "dealer_blackjack"

        player_total = self.hand_total(hand.cards)

        if dealer_bust:
            return hand.bet, "win"

        if player_total > dealer_total:
            return hand.bet, "win"

        if player_total < dealer_total:
            return -hand.bet, "lose"

        return 0.0, "push"

    def _clone_hands(self) -> list[Hand]:
        return [
            Hand(
                cards=list(hand.cards),
                bet=hand.bet,
                hand_id=hand.hand_id,
                parent_hand_id=hand.parent_hand_id,
                ancestor_hand_ids=tuple(hand.ancestor_hand_ids),
                is_split_hand=hand.is_split_hand,
                split_from_aces=hand.split_from_aces,
                doubled=hand.doubled,
                surrendered=hand.surrendered,
                stood=hand.stood,
                busted=hand.busted,
                finished=hand.finished,
                took_action=hand.took_action,
                split_count=hand.split_count,
            )
            for hand in self.state.hands
        ]

    def hand_summary(self, hand: Hand) -> dict[str, object]:
        total, soft = self.hand_value(hand.cards)

        return {
            "hand_id": hand.hand_id,
            "parent_hand_id": hand.parent_hand_id,
            "ancestor_hand_ids": list(hand.ancestor_hand_ids),
            "cards": [self.rank_label(card) for card in hand.cards],
            "total": total,
            "soft": soft,
            "bet": hand.bet,
            "finished": hand.finished,
            "busted": hand.busted,
            "stood": hand.stood,
            "doubled": hand.doubled,
            "surrendered": hand.surrendered,
            "split_from_aces": hand.split_from_aces,
            "is_blackjack": self.is_blackjack(hand.cards) and not hand.is_split_hand,
        }

    def snapshot(self) -> dict[str, object]:
        dealer_total, dealer_soft = self.hand_value(self.state.dealer_cards)

        result_payload = None

        if self.state.result is not None:
            result_payload = {
                "dealer_cards": [
                    self.rank_label(card) for card in self.state.result.dealer_cards
                ],
                "dealer_total": self.hand_total(self.state.result.dealer_cards),
                "hand_payouts": list(self.state.result.hand_payouts),
                "player_hands": [
                    self.hand_summary(hand) for hand in self.state.result.player_hands
                ],
                "insurance_payout": self.state.result.insurance_payout,
                "total_payout": self.state.result.total_payout,
                "outcome_labels": list(self.state.result.outcome_labels),
            }

        # While the round is live, only the dealer's upcard is known.
        # The hole card and full dealer total are revealed only once the round is over.
        if self.state.round_over:
            dealer_cards_visible = [
                self.rank_label(card) for card in self.state.dealer_cards
            ]
            dealer_total_visible: int | None = dealer_total
            dealer_soft_visible: bool | None = dealer_soft
        else:
            dealer_cards_visible = [self.rank_label(self.dealer_upcard())]
            dealer_total_visible = None
            dealer_soft_visible = None

        return {
            "dealer_upcard": self.rank_label(self.dealer_upcard()),
            "dealer_upcard_value": self.dealer_upcard_value(),
            "dealer_cards": dealer_cards_visible,
            "dealer_total_if_revealed": dealer_total_visible,
            "dealer_soft_if_revealed": dealer_soft_visible,
            "hands": [self.hand_summary(hand) for hand in self.state.hands],
            "active_index": None if self.state.round_over else self.state.active_index,
            "available_actions": self.current_actions(),
            "insurance_available": self.insurance_available(),
            "insurance_taken": self.state.insurance_taken,
            "insurance_bet": self.state.insurance_bet,
            "round_over": self.state.round_over,
            "result": result_payload,
        }
