# =============================================================================
#  test_rules.py  |  Tests for cards.py and rules.py
# -----------------------------------------------------------------------------
#  What lives here: checks of the deck, dealing, card names, and every rule function
#                   (minimum contract, trump eligibility, following suit, trick winner,
#                   redeal eligibility, scoring, cheap-card order).
#  Who uses it:     python -m unittest.
#  Why separate:    the rules are pure functions, so they are tested without an engine.
# =============================================================================

import random
import unittest

from tarneebot.game.cards import Card, Suit, deal_cards, full_deck
from tarneebot.game.rules import (can_request_redeal, cheap_card_key, eligible_suits,
                            legal_cards, minimum_contract, score_changes, trick_winner)
from tarneebot.game.state import PlayedCard


def plays(*cards):
    """Turns (seat, card name) pairs into PlayedCard records for a trick."""
    return tuple(PlayedCard(p, Card.parse(card)) for p, card in enumerate(cards))


class CardAndRuleTests(unittest.TestCase):
    """Tests for the deck, dealing, and each rule function in rules.py."""

    def test_deck_and_seeded_deal(self):
        """Checks the deck has 52 unique cards and a seed always deals the same hands."""

        hands = deal_cards(random.Random(42))
        self.assertEqual(tuple(map(len, hands)), (13,) * 4)
        self.assertEqual({c for hand in hands for c in hand}, set(full_deck()))
        self.assertEqual(hands, deal_cards(random.Random(42)))
        self.assertNotEqual(hands, deal_cards(random.Random(43)))

    def test_deal_is_4_4_4_1_from_dealers_right_dealer_last(self):
        """Checks cards are dealt 4-4-4-1, starting on the dealer's right and ending with the dealer."""

        class NoShuffle:
            """
            A stand-in for random.Random that keeps the deck in order, so the test
            can see exactly who got which card.
            """

            def shuffle(self, deck):
                """Leaves the deck unshuffled."""
                pass

        deck = full_deck()
        for dealer in range(4):
            hands = deal_cards(NoShuffle(), dealer)
            first, last = (dealer + 1) % 4, dealer
            self.assertTrue(set(deck[0:4]) <= set(hands[first]))       # first packet of 4
            self.assertTrue(set(deck[12:16]) <= set(hands[dealer]))    # dealer's first packet
            self.assertIn(deck[48], hands[first])                      # final round: 1 each
            self.assertIn(deck[51], hands[last])                       # dealer gets the last card
            self.assertEqual({c for hand in hands for c in hand}, set(deck))

    def test_card_names_and_validation(self):
        """Checks card names print and parse correctly and invalid cards are rejected."""

        for card in full_deck():
            self.assertEqual(Card.parse(str(card)), card)
        self.assertEqual(Card.parse(" th "), Card(Suit.HEARTS, 10))
        for text in ("", "1C", "15S", "XYZ", "ASD"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                Card.parse(text)
        with self.assertRaises(ValueError):
            Card(Suit.SPADES, True)

    def test_minimum_contract_boundaries(self):
        """Checks the minimum bid for each trump length, including the 6/7 and 12/13 edges."""

        for count, expected in ((0, 7), (6, 7), (7, 8), (8, 9), (12, 13), (13, 13)):
            with self.subTest(count=count):
                self.assertEqual(minimum_contract(count), expected)
        for count in (-1, 14, True):
            with self.assertRaises(ValueError):
                minimum_contract(count)

    def test_suit_eligibility_is_checked_separately(self):
        """Checks a long suit can be blocked as trump while other suits stay allowed."""

        for count in (6, 7, 8, 12, 13):
            hand = tuple(Card(Suit.HEARTS, rank) for rank in range(2, 2 + count))
            hand += tuple(Card(Suit.CLUBS, rank) for rank in range(2, 15 - count))
            minimum = minimum_contract(count)
            self.assertIn(Suit.HEARTS, eligible_suits(hand, minimum))
            if minimum > 7:
                self.assertNotIn(Suit.HEARTS, eligible_suits(hand, minimum - 1))
            self.assertIn(Suit.DIAMONDS, eligible_suits(hand, 7))
        for bid in (6, 14, True):
            self.assertEqual(eligible_suits(hand, bid), ())

    def test_follow_suit_and_optional_trump(self):
        """Checks players must follow suit, but may play anything (no forced trump) when void."""

        hand = tuple(map(Card.parse, ("2H", "AH", "AS", "2C")))
        self.assertEqual(legal_cards(hand, plays("3H")), hand[:2])
        self.assertEqual(legal_cards(hand, plays("3D")), hand)
        self.assertEqual(legal_cards(hand, ()), hand)

    def test_trump_and_led_suit_winners(self):
        """Checks the highest trump wins, otherwise the highest card of the led suit."""

        fixtures = [(('2H', 'AH', 'KS', 'AS'), 3),
                    (('AH', '2S', 'KS', 'KH'), 2),
                    (('3H', 'AD', '2H', 'KC'), 0),
                    (('2C', 'AC', 'KC', 'QC'), 1)]
        for cards, winner in fixtures:
            with self.subTest(cards=cards):
                self.assertEqual(trick_winner(plays(*cards), Suit.SPADES), winner)
        with self.assertRaises(ValueError):
            trick_winner((), Suit.CLUBS)

    def test_no_honor_redeal_rule(self):
        """Checks only hands with no J, Q, K or A may ask for a redeal."""

        low = tuple(Card(Suit.CLUBS, rank) for rank in range(2, 11))
        self.assertTrue(can_request_redeal(low))
        for rank in range(11, 15):
            self.assertFalse(can_request_redeal(low + (Card(Suit.HEARTS, rank),)))

    def test_scoring_examples_for_both_teams(self):
        """Checks the docs/rules.md scoring examples for both bidding teams."""

        for bid, own, changes in ((9, 10, (10, 0)), (9, 8, (-9, 5)), (13, 13, (13, 0)),
                                  (7, 0, (-7, 13)), (7, 7, (7, 0))):
            self.assertEqual(score_changes(0, bid, (own, 13 - own)), changes)
            self.assertEqual(score_changes(1, bid, (13 - own, own)), changes[::-1])

    def test_invalid_score_totals(self):
        """Checks scoring rejects trick totals that do not add up to 13."""
        for totals in ((6, 6), (-1, 14), (True, 12), (13,)):
            with self.assertRaises(ValueError):
                score_changes(0, 7, totals)

    def test_cheap_card_order(self):
        """Checks the cheap-card order: non-trump before trump, then low rank first."""
        cards = tuple(map(Card.parse, ("2S", "AC", "3H", "2D", "2C")))
        ordered = sorted(cards, key=lambda c: cheap_card_key(c, Suit.SPADES))
        self.assertEqual(list(map(str, ordered)), ["2C", "2D", "3H", "AC", "2S"])
