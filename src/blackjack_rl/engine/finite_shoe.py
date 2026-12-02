from __future__ import annotations

from blackjack_rl.engine.base import RANKS, BlackjackEngine, Rules


class FiniteDeckEngine(BlackjackEngine):
    """A BlackjackEngine that deals from a finite, shuffled shoe.

    The base engine models an infinite deck: every card is drawn
    uniformly at random with replacement, so card
    composition never changes.

    This subclass builds a shoe of num_decks standard 52-card decks and
    deals from it without replacement, so cards deplete as they would
    at a table.

    Gameplay settlement is inherited from BlackjackEngine. The subclass
    also tracks publicly exposed cards, reveals the hole card at round
    settlement, and exports shoe and count information in snapshots.

    The shoe is reshuffled before a round if the remaining card count
    falls below the threshold set by the cut card and minimum reserve.
    The reserve reduces exhaustion risk but does not guarantee enough
    cards for every possible round. Exhaustion during play raises an
    error and invalidates the run.
    """

    MIN_DECKS = 1
    MAX_DECKS = 8

    # Minimum cards required before starting a round.
    # This reserve reduces the risk of exhaustion.
    # The engine raises an error if the shoe runs out during play.
    SAFETY_MARGIN = 25

    # Five prespecified bins for the public Hi-Lo running count.
    # The dealer hole card enters the count only after the round ends.
    # All six algorithms receive the same five-level count feature.
    COUNT_BIN_LABELS = (
        "at_most_minus_6",
        "minus_5_to_minus_2",
        "minus_1_to_1",
        "2_to_5",
        "at_least_6",
    )

    def __init__(
        self,
        num_decks: int = 6,
        penetration: float = 0.75,
        rules: Rules | None = None,
        seed: int | None = None,
    ):
        if not isinstance(num_decks, int) or not (
            self.MIN_DECKS <= num_decks <= self.MAX_DECKS
        ):
            raise ValueError(
                f"num_decks must be an integer from {self.MIN_DECKS} to {self.MAX_DECKS}"
            )

        if not (0.0 < penetration <= 1.0):
            raise ValueError("penetration must be in (0, 1]")

        super().__init__(rules=rules, seed=seed)

        self.num_decks = num_decks
        self.penetration = penetration
        self._shoe: list[int] = []
        self._cut_index = 0
        self._dealt = 0
        self._shoe_id = 0
        self._running_count = 0
        self._pending_hole_count = 0
        self._initial_deal_draw_index: int | None = None

        self._reshuffle()

    def total_cards(self) -> int:
        return 52 * self.num_decks

    def _build_shoe(self) -> list[int]:
        # Each standard deck has four cards of every rank, numbered 1 through 13.
        # Ten, jack, queen, and king are all valued as ten by card_value().
        return [rank for rank in RANKS for _ in range(4 * self.num_decks)]

    def _reshuffle(self) -> None:
        self._shoe = self._build_shoe()
        self.rng.shuffle(self._shoe)
        self._cut_index = int(len(self._shoe) * self.penetration)
        self._dealt = 0
        self._shoe_id += 1
        self._running_count = 0
        self._pending_hole_count = 0
        self._initial_deal_draw_index = None

    @staticmethod
    def hilo_value(rank: int) -> int:
        """Return the standard Hi-Lo contribution for one card rank."""

        if 2 <= rank <= 6:
            return 1
        if rank == 1 or rank >= 10:
            return -1
        return 0

    @property
    def running_count(self) -> int:
        """Public running count, excluding a dealer hole card while hidden."""

        return self._running_count

    @property
    def count_bucket(self) -> int:
        """Map the public running count to the prespecified five-level feature."""

        count = self.running_count
        if count <= -6:
            return 0
        if count <= -2:
            return 1
        if count <= 1:
            return 2
        if count <= 5:
            return 3
        return 4

    def _reveal_hole_card(self) -> None:
        if self._pending_hole_count:
            self._running_count += self._pending_hole_count
            self._pending_hole_count = 0

    @property
    def shoe_id(self) -> int:
        """Stable cluster identifier for rounds dealt from the same shoe."""
        return self._shoe_id

    def cards_remaining(self) -> int:
        return len(self._shoe)

    def penetration_remaining_threshold(self) -> int:
        """Cards-left threshold implied by the penetration/cut-card rule.

        The shoe is reshuffled when cards_remaining() is strictly below
        this threshold. For example, with one deck and 75% penetration,
        this returns 14, meaning the shoe is reshuffled once 13 or
        fewer cards remain.
        """
        return self.total_cards() - self._cut_index + 1

    def reshuffle_threshold(self) -> int:
        """Cards-left threshold used before starting a new round.

        The shoe is reshuffled when cards_remaining() is strictly below
        this value. This combines the cut-card penetration rule with the
        fixed safety reserve that reduces exhaustion risk
        during long rounds.
        """
        return max(self.penetration_remaining_threshold(), self.SAFETY_MARGIN)


    def needs_reshuffle(self) -> bool:
        return self.cards_remaining() < self.reshuffle_threshold()

    def reshuffle_if_needed(self) -> bool:
        """Reshuffle the shoe if needed and report whether it happened."""
        if not self.needs_reshuffle():
            return False
        self._reshuffle()
        return True

    def draw_rank(self) -> int:
        # Scripted cards take priority over the physical shoe in deterministic tests.
        if self._scripted_draws:
            return self._scripted_draws.pop(0)

        if not self._shoe:
            raise RuntimeError(
                "finite shoe exhausted during a round; this run is invalid"
            )

        self._dealt += 1
        rank = self._shoe.pop()
        contribution = self.hilo_value(rank)
        if self._initial_deal_draw_index == 3:
            # The fourth card drawn by BlackjackEngine.new_round is the dealer hole card.
            # It joins the public count only when the round ends.
            self._pending_hole_count = contribution
        else:
            self._running_count += contribution
        if self._initial_deal_draw_index is not None:
            self._initial_deal_draw_index += 1
        return rank

    def reset_seed(self, seed: int | None) -> None:
        # For reproducibility, resetting the seed should also rebuild and reshuffle the shoe,
        # not merely reseed the random generator and keep the current partially depleted shoe.
        super().reset_seed(seed)
        self._reshuffle()

    def new_round(
        self,
        bet: int = 1,
        player_cards: list[int] | None = None,
        dealer_cards: list[int] | None = None,
        future_cards: list[int] | None = None,
    ) -> dict[str, object]:
        self.reshuffle_if_needed()
        self._pending_hole_count = 0
        self._initial_deal_draw_index = 0
        snapshot = super().new_round(
            bet=bet,
            player_cards=player_cards,
            dealer_cards=dealer_cards,
            future_cards=future_cards,
        )
        self._initial_deal_draw_index = None
        if bool(snapshot["round_over"]):
            self._reveal_hole_card()
            snapshot = super().snapshot()
        return self._extend_snapshot(snapshot)

    def step(self, action: str) -> dict[str, object]:
        snapshot = super().step(action)
        if bool(snapshot["round_over"]):
            self._reveal_hole_card()
            snapshot = super().snapshot()
        return self._extend_snapshot(snapshot)

    def take_insurance(self, take: bool) -> dict[str, object]:
        snapshot = super().take_insurance(take)
        if bool(snapshot["round_over"]):
            self._reveal_hole_card()
            snapshot = super().snapshot()
        return self._extend_snapshot(snapshot)

    def _extend_snapshot(self, snap: dict[str, object]) -> dict[str, object]:
        snap.update(
            {
                "shoe_id": self.shoe_id,
                "num_decks": self.num_decks,
                "penetration": self.penetration,
                "cards_remaining": self.cards_remaining(),
                "cards_dealt": self._dealt,
                "running_count": self.running_count,
                "count_bucket": self.count_bucket,
                "count_bucket_label": self.COUNT_BIN_LABELS[self.count_bucket],
            }
        )
        return snap

    def snapshot(self) -> dict[str, object]:
        """Extend the base snapshot with finite-shoe evaluation metadata."""
        return self._extend_snapshot(super().snapshot())
