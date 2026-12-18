"""The Ostrell Rail case, generated from one seed.

Every table draws from its own numpy Generator, spawned from SEED and the SHA-256 of
the table's label. Changing one table's parameters therefore leaves every other
table's bytes unchanged. Run `python -m lib.world --write` to write the data, and
`python -m lib.world --check` to regenerate in memory and compare hashes.
"""
import hashlib
import itertools
import json
import os
import sys
import tomllib
from datetime import date, timedelta
from pathlib import Path

from lib import SEED  # first: threads and seeds are fixed before numpy loads

import numpy as np

RAILWAY = "Ostrell Rail"
DOMAIN = "ostrell.example"
DECLINED = "NOT IN TARIFF"
TIMETABLE_START = date(2027, 1, 18)  # a Monday
TIMETABLE_DAYS = 28
QUESTION_WINDOW = (date(2027, 1, 4), date(2027, 9, 30))
TARIFF_VERSIONS = (("tariff-2027-01", date(2027, 1, 4)), ("tariff-2027-07", date(2027, 7, 5)))
AMENDED_COUNT = 20
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "railway"

LINES = ["Sallow", "Wrenhill", "Mardell", "Tollmere", "Quennel"]
PATTERNS = ["day", "night"]
STATION_NAMES = [
    "Larkspur Mere", "Mallow Green", "Harrow Field", "Linden Hollow", "Velvet Tor", "Kiln Brook",
    "Ravel Wick", "Cairn Ferry", "Bramble Lantern", "Quilt Moor", "Alder Stile", "Tansy Ford",
    "Cobble Reach", "Dapple Gate", "Eddy Knoll", "Fennel Pass", "Gorse Ridge", "Hazel Stoke",
    "Ivy Sluice", "Juniper Crest", "Kestrel Lane", "Lichen Wold", "Marl Corner", "Nettle Hythe",
    "Osier Bank", "Pewter Vale", "Heather Bend", "Rowan Sike", "Sorrel Weir", "Thistle Combe",
    "Umber Holt", "Vetch Cross", "Willow Staithe", "Yarrow Fold", "Ashen Moor", "Brindle Mill",
    "Clover Hay", "Dunlin Quay", "Elm Tarn", "Flint Wharf",
]
CARDS = ["young", "adult", "senior"]
AGE_BANDS = ["16 to 25", "26 to 60", "61 and over"]
CARD_BAND = {"young": "16-25", "adult": "26-60", "senior": "61+"}
TICKETS = ["single", "return", "day"]
TICKET_TYPES = ["advance", "standard", "flexible"]
DISTANCES = ["short", "medium", "long"]
PETS = ["small caged pets", "assistance dogs", "large dogs"]
MONTHS = ["1-month", "3-month", "12-month"]
GROUP_SIZES = ["6 to 9", "10 to 19", "20 or more"]
MODES = ["boarding", "alighting", "connection"]
SEAT_KINDS = ["window", "aisle"]

PART_NAMES = {1: "Tickets", 2: "Fares", 3: "Railcards", 4: "Refunds", 5: "Bikes", 6: "Pets",
              7: "Luggage", 8: "Assistance", 9: "Groups", 10: "Season tickets",
              11: "Delay compensation", 12: "Disruption"}
PART_COUNTS = {1: 14, 2: 14, 3: 14, 4: 14, 5: 13, 6: 13, 7: 13, 8: 13, 9: 13, 10: 13, 11: 13, 12: 13}

# Clause families. A family's grid gives one clause per combination of parameters.
# `forced` families are planted near-miss pairs, always included in their part.
FAMILIES = [
    dict(key="ticket_validity", part=1, kind="int", unit="hours", lo=2, hi=24,
         subj="validity of a {ticket} ticket on the {line} Line", grid=dict(ticket=TICKETS, line=LINES)),
    dict(key="ticket_change_fee", part=1, kind="gbp", lo=200, hi=1500, step=50,
         subj="fee to change a {ticket} ticket on the {line} Line", grid=dict(ticket=TICKETS, line=LINES)),
    dict(key="seat_reservation", part=1, kind="yesno",
         subj="advance seat reservation on {pattern} services of the {line} Line",
         grid=dict(pattern=PATTERNS, line=LINES)),
    dict(key="fare_single", part=2, kind="gbp", lo=240, hi=4800, step=10,
         subj="standard single fare for {dist} journeys on the {line} Line", grid=dict(dist=DISTANCES, line=LINES)),
    dict(key="fare_return", part=2, kind="gbp", lo=400, hi=9600, step=10,
         subj="standard return fare for {dist} journeys on the {line} Line", grid=dict(dist=DISTANCES, line=LINES)),
    dict(key="fare_first_supplement", part=2, kind="gbp", lo=300, hi=3000, step=10,
         subj="first class supplement for {dist} journeys", grid=dict(dist=DISTANCES)),
    dict(key="rc_discount", part=3, kind="pct", lo=10, hi=40, step=5, forced=True,
         subj="railcard discount for passengers aged {age}", grid=dict(age=AGE_BANDS)),
    dict(key="rc_price", part=3, kind="gbp", lo=2500, hi=9500, step=10,
         subj="price of a {card} railcard for one year", grid=dict(card=CARDS)),
    dict(key="rc_stack_group", part=3, kind="yesno",
         subj="combining a {card} railcard with a group booking", grid=dict(card=CARDS)),
    dict(key="rc_validity", part=3, kind="int", unit="years", lo=2, hi=3,
         subj="validity of a {card} railcard", grid=dict(card=CARDS)),
    dict(key="rc_replacement", part=3, kind="gbp", lo=500, hi=2000, step=10,
         subj="replacement fee for a lost {card} railcard", grid=dict(card=CARDS)),
    dict(key="refund_fee", part=4, kind="pct", lo=0, hi=50, step=5, forced=True,
         subj="refund fee on {ticket} tickets requested {timing}",
         grid=dict(ticket=TICKET_TYPES, timing=["before departure", "after departure"])),
    dict(key="refund_window", part=4, kind="int", unit="days", lo=7, hi=60,
         subj="refund request window for {ticket} tickets", grid=dict(ticket=TICKET_TYPES)),
    dict(key="refund_card", part=4, kind="yesno",
         subj="refund to the original payment card for {ticket} tickets", grid=dict(ticket=TICKET_TYPES)),
    dict(key="refund_minimum", part=4, kind="gbp", lo=100, hi=500, step=10,
         subj="minimum refund amount for {ticket} tickets", grid=dict(ticket=TICKET_TYPES)),
    dict(key="bike_fee", part=5, kind="gbp", lo=200, hi=1200, step=10,
         subj="bicycle reservation fee on {pattern} services of the {line} Line", grid=dict(pattern=PATTERNS, line=LINES)),
    dict(key="bike_spaces", part=5, kind="int", lo=2, hi=10,
         subj="bicycle spaces on {pattern} services of the {line} Line", grid=dict(pattern=PATTERNS, line=LINES)),
    dict(key="bike_folding", part=5, kind="yesno",
         subj="carriage of folding bicycles on {pattern} services of the {line} Line", grid=dict(pattern=PATTERNS, line=LINES)),
    dict(key="pet_fee", part=6, kind="gbp", lo=100, hi=1500, step=10,
         subj="fee for a {pet} travelling with a passenger", grid=dict(pet=PETS)),
    dict(key="pet_allowed", part=6, kind="yesno",
         subj="carriage of a {pet} on {pattern} services of the {line} Line",
         grid=dict(pet=PETS, pattern=PATTERNS, line=LINES)),
    dict(key="pet_count", part=6, kind="int", lo=1, hi=2,
         subj="number of {pet} allowed per passenger", grid=dict(pet=PETS)),
    dict(key="bag_count", part=7, kind="int", lo=1, hi=3,
         subj="number of large bags allowed per passenger on the {line} Line", grid=dict(line=LINES)),
    dict(key="bag_length", part=7, kind="int", unit="centimetres", lo=60, hi=120, step=5,
         subj="maximum length of one large bag on the {line} Line", grid=dict(line=LINES)),
    dict(key="bag_fee", part=7, kind="gbp", lo=300, hi=2000, step=10,
         subj="charge for an extra large bag on the {line} Line", grid=dict(line=LINES)),
    dict(key="bag_floor", part=7, kind="yesno",
         subj="bags kept on the floor of {pattern} services of the {line} Line", grid=dict(pattern=PATTERNS, line=LINES)),
    dict(key="assist_notice", part=8, kind="int", unit="hours", lo=2, hi=48,
         subj="notice needed to book assistance for {mode} on the {line} Line", grid=dict(mode=MODES, line=LINES)),
    dict(key="assist_free", part=8, kind="yesno",
         subj="assistance for passengers with step-free access on the {line} Line", grid=dict(line=LINES)),
    dict(key="assist_companion", part=8, kind="gbp", lo=100, hi=800, step=10,
         subj="companion fee on the {line} Line", grid=dict(line=LINES)),
    dict(key="group_min", part=9, kind="int", unit="passengers", lo=6, hi=12,
         subj="minimum party size for a group booking on the {line} Line", grid=dict(line=LINES)),
    dict(key="group_discount", part=9, kind="pct", lo=5, hi=30, step=5,
         subj="group discount for parties of {size}", grid=dict(size=GROUP_SIZES)),
    dict(key="group_fee", part=9, kind="gbp", lo=100, hi=1000, step=10,
         subj="group administration fee for parties of {size}", grid=dict(size=GROUP_SIZES)),
    dict(key="group_split", part=9, kind="yesno",
         subj="splitting payment for a group booking on {pattern} services", grid=dict(pattern=PATTERNS)),
    dict(key="season_price", part=10, kind="gbp", lo=1000, hi=9600, step=10,
         subj="price of a {months} season ticket on the {line} Line", grid=dict(months=MONTHS, line=LINES)),
    dict(key="season_auto", part=10, kind="yesno",
         subj="automatic renewal of a {months} season ticket", grid=dict(months=MONTHS)),
    dict(key="season_grace", part=10, kind="int", unit="days", lo=2, hi=14,
         subj="grace period after a {months} season ticket expires", grid=dict(months=MONTHS)),
    dict(key="delay_day", part=11, kind="int", unit="minutes", lo=15, hi=60, step=5, forced=True,
         subj="delay on day services of the {line} Line needed for compensation", grid=dict(line=LINES)),
    dict(key="delay_night", part=11, kind="int", unit="minutes", lo=20, hi=90, step=5, forced=True,
         subj="delay on night services of the {line} Line needed for compensation", grid=dict(line=LINES)),
    dict(key="delay_claim_days", part=11, kind="int", unit="days", lo=14, hi=60,
         subj="window for claiming delay compensation on the {line} Line", grid=dict(line=LINES)),
    dict(key="delay_amount", part=11, kind="gbp", lo=200, hi=2000, step=10,
         subj="compensation paid per delay on the {line} Line", grid=dict(line=LINES)),
    dict(key="cancel_refund", part=12, kind="yesno",
         subj="full refund when the railway cancels a service on the {line} Line", grid=dict(line=LINES)),
    dict(key="rebook_fee", part=12, kind="gbp", lo=100, hi=600, step=10,
         subj="fee for rebooking after a cancellation on the {line} Line", grid=dict(line=LINES)),
    dict(key="disruption_minutes", part=12, kind="int", unit="minutes", lo=20, hi=60,
         subj="delay that triggers a replacement offer on the {line} Line", grid=dict(line=LINES)),
    dict(key="engineering_notice", part=12, kind="int", unit="hours", lo=24, hi=168, step=24,
         subj="notice of planned engineering work on the {line} Line", grid=dict(line=LINES)),
]
FAMILY = {f["key"]: f for f in FAMILIES}

LEAD_NUMBER = ["The {s} is {v}.", "{S} is set at {v}.", "The published figure for the {s} is {v}."]
LEAD_YESNO = ["{S} is {v}.", "{S} is {v}, subject to the conditions below.", "The rule is that {s} is {v}."]
# Traveller phrasings of each policy family, filled from the clause's own combo. Each asks for exactly the
# clause's figure or yes/no; none copies the clause subject. Delay phrasings keep the day/night and line words,
# so a night question still shares most of its words with the day clause (a planted near miss).
ASK_POLICY = {
    "ticket_validity": ["how many hours is a {ticket} ticket for the {line} line good for once bought?",
                        "for how long after buying can I still travel on a {ticket} ticket on the {line} line?",
                        "I bought a {ticket} ticket for the {line} line, so how many hours does it stay valid?"],
    "ticket_change_fee": ["if I need to swap my {ticket} ticket on the {line} line for another time, what do I pay?",
                          "how much is the charge for moving a {ticket} ticket on the {line} line to a different train?",
                          "what would it cost to change the booking on my {line} line {ticket} ticket?"],
    "seat_reservation": ["can I book a seat in advance on {pattern} trains on the {line} line?",
                         "is it possible to reserve a particular seat for {pattern} services on the {line} line?",
                         "do {pattern} services on the {line} line let me pick my seat ahead of time?"],
    "fare_single": ["what does a one-way ticket cost for a {dist} trip on the {line} line?",
                    "how much is a single fare for a {dist} journey on the {line} line?",
                    "I'm going a {dist} distance one way on the {line} line; what's the standard price?"],
    "fare_return": ["what is the price of a round trip covering a {dist} journey on the {line} line?",
                    "how much is a return fare for a {dist} trip on the {line} line?",
                    "I want to go out and come back on a {dist} route on the {line} line; what's the standard cost?"],
    "fare_first_supplement": ["how much extra do I pay to upgrade to first class on a {dist} journey?",
                              "what is the first class surcharge on a {dist} trip?",
                              "if I want first class for a {dist} journey, what is the added amount on top of the fare?"],
    "rc_discount": ["how much off the fare does a railcard give to passengers aged {age}?",
                    "what percentage reduction applies for someone aged {age} with a railcard?",
                    "if I'm aged {age}, how much cheaper are my fares with a railcard?"],
    "rc_price": ["what do I pay for a {card} railcard for a year?",
                 "how much does a one-year {card} railcard cost?",
                 "what's the annual price of the {card} railcard?"],
    "rc_stack_group": ["can a holder of a {card} railcard also get the discount on a group booking?",
                       "does the {card} railcard still apply when I book for a group?",
                       "may I use my {card} railcard alongside group pricing?"],
    "rc_validity": ["how many years does a {card} railcard last before it has to be renewed?",
                    "for how long is a {card} railcard valid once issued?",
                    "when I buy a {card} railcard, how many years does it run for?"],
    "rc_replacement": ["if I lose my {card} railcard, how much is a new one?",
                       "what is the charge for a replacement {card} railcard after it goes missing?",
                       "my {card} railcard has been lost; what fee applies to get a duplicate?"],
    "refund_fee": ["what share of the fare is kept as a fee when a {ticket} ticket is refunded {timing}?",
                   "if I ask for my money back on a {ticket} ticket {timing}, what percentage is deducted?",
                   "how much of a {ticket} fare do I lose to the refund charge if I cancel {timing}?"],
    "refund_window": ["how many days do I have to ask for a refund on a {ticket} ticket?",
                      "what is the deadline for claiming money back on a {ticket} ticket?",
                      "after buying a {ticket} ticket, how long can I wait before I can no longer ask for a refund?"],
    "refund_card": ["does a refund for a {ticket} ticket go back onto the card I paid with?",
                    "will money for a {ticket} ticket be returned to the same card it was bought with?",
                    "can a refund on a {ticket} ticket be paid into the bank card used at purchase?"],
    "refund_minimum": ["what is the lowest amount that a refund on a {ticket} ticket has to reach to be paid?",
                       "how small can a refund on a {ticket} ticket be before it is not worth paying?",
                       "below what sum does a {ticket} ticket refund get no payment at all?"],
    "bike_fee": ["how much is it to reserve a space for my bicycle on {pattern} trains of the {line} line?",
                 "what fee applies to book a bike place on a {pattern} service on the {line} line?",
                 "if I'm taking a bike on the {line} line {pattern} service, what do I pay for the reservation?"],
    "bike_spaces": ["how many bicycles can fit on a {pattern} service of the {line} line?",
                    "what is the number of bike spaces on {pattern} trains of the {line} line?",
                    "how many bikes can one {pattern} train on the {line} line carry?"],
    "bike_folding": ["can I bring a folding bike onto {pattern} services of the {line} line?",
                     "is a folded bicycle carried on the {line} line during {pattern} services?",
                     "may a folding bicycle travel on a {pattern} train on the {line} line?"],
    "pet_fee": ["what do I pay to bring {pet} with me?",
                "how much is the charge when a traveller brings {pet}?",
                "I'm travelling with {pet}; what is the fee?"],
    "pet_allowed": ["can I take {pet} on a {pattern} service of the {line} line?",
                    "are {pet} allowed on the {line} line's {pattern} trains?",
                    "would {pet} be carried on a {pattern} train running on the {line} line?"],
    "pet_count": ["how many of {pet} may one passenger bring along?",
                  "what is the maximum number of {pet} a single traveller can have?",
                  "if I'm bringing animals, how many {pet} can each passenger take?"],
    "bag_count": ["how many large bags is each passenger allowed on the {line} line?",
                  "what is the limit on big bags per traveller on the {line} line?",
                  "how many oversized suitcases can I carry free on a {line} line train?"],
    "bag_length": ["what is the longest a single large bag can be on the {line} line?",
                   "how many centimetres long can one big bag be for the {line} line?",
                   "what size limit applies to one oversized suitcase on the {line} line?"],
    "bag_fee": ["what is charged for taking a second large bag on the {line} line?",
                "how much extra does a traveller pay for an additional big bag on the {line} line?",
                "if I bring one more suitcase than allowed on the {line} line, what is the fee?"],
    "bag_floor": ["may luggage be left on the floor of a {pattern} train on the {line} line?",
                  "are large bags allowed to sit on the floor during {pattern} services of the {line} line?",
                  "can I put my bag down on the floor of a {line} line {pattern} service?"],
    "assist_notice": ["how many hours' notice must be given to arrange help for {mode} on the {line} line?",
                      "how far ahead do I need to request assistance for {mode} on the {line} line?",
                      "I need help with {mode} on the {line} line; how early do I have to book it?"],
    "assist_free": ["is assistance provided to passengers who have step-free access needs on the {line} line?",
                    "do people who need step-free access get help on the {line} line?",
                    "if I cannot use steps, will I get assistance on the {line} line?"],
    "assist_companion": ["what is charged for a companion travelling with someone on the {line} line?",
                         "how much does a carer's travel companion cost on the {line} line?",
                         "if I need someone to travel with me on the {line} line, what is the fee for them?"],
    "group_min": ["how many people do I need in my party to qualify as a group on the {line} line?",
                  "what is the smallest group size that can make a booking on the {line} line?",
                  "how big does my party need to be to book as a group for the {line} line?"],
    "group_discount": ["what discount does a party of {size} people get?",
                       "how much off is a group booking for {size} travellers?",
                       "we are a group of {size}; what percentage do we save?"],
    "group_fee": ["what admin charge is added when a group of {size} books?",
                  "how much is the administration fee for a party of {size}?",
                  "for a booking covering {size} passengers, what is the fee for handling it?"],
    "group_split": ["can a group booking on {pattern} services be paid for by several people?",
                    "may a party travelling on {pattern} trains split the payment between members?",
                    "is it allowed to divide the cost of a {pattern} group booking between the travellers?"],
    "season_price": ["what is the price of a {months} season ticket for the {line} line?",
                     "how much would I pay for a {months} season ticket covering the {line} line?",
                     "what would it cost to buy a {months} season for the {line} line?"],
    "season_auto": ["does a {months} season ticket renew automatically?",
                    "will a {months} season ticket be renewed without me doing anything?",
                    "is there automatic renewal for the {months} season option?"],
    "season_grace": ["how many days after a {months} season ticket runs out can I still use it?",
                     "what is the grace period once a {months} season ticket has expired?",
                     "if my {months} season ends, how long do I have before the ticket lapses fully?"],
    "delay_day": ["how long a delay on day services of the {line} Line has to be before compensation is paid?",
                  "on the {line} Line, what delay on a day service is needed for compensation?",
                  "my day service on the {line} Line was delayed; how many minutes must the delay be for compensation to be due?"],
    "delay_night": ["how long a delay on night services of the {line} Line has to be before compensation is paid?",
                    "on the {line} Line, what delay on a night service is needed for compensation?",
                    "my night service on the {line} Line was delayed; how many minutes must the delay be for compensation to be due?"],
    "delay_claim_days": ["how many days do I have to claim delay compensation on the {line} Line?",
                         "after a late train on the {line} Line, what is the deadline for putting in a claim?",
                         "how long after a delay on the {line} Line can I still ask for compensation?"],
    "delay_amount": ["how much compensation is paid for each late train on the {line} Line?",
                     "what is the payout per delayed service on the {line} Line?",
                     "if my {line} Line train is late, how much money do I get back?"],
    "cancel_refund": ["if the railway cancels a {line} Line train, do I get all my money back?",
                      "is a full refund due when a {line} Line service is called off?",
                      "when a {line} Line service is cancelled, am I entitled to the whole fare returned?"],
    "rebook_fee": ["if my {line} Line journey is cancelled and I rebook, what do I pay?",
                   "how much is the charge for changing to another train after a cancellation on the {line} Line?",
                   "what fee applies when I rebook onto a different service after the {line} Line cancels my train?"],
    "disruption_minutes": ["how long a delay on the {line} Line gets me an offer of a replacement journey?",
                           "after how many minutes late on the {line} Line will I be offered another way to travel?",
                           "how late must a {line} Line service run before the railway offers a replacement?"],
    "engineering_notice": ["how far in advance does the railway have to warn about planned engineering work on the {line} Line?",
                           "what is the minimum notice given before engineering works on the {line} Line?",
                           "how many hours ahead are passengers told about works on the {line} Line?"],
}


def ask_policy(r, clause):
    """One traveller phrasing of the clause's question, drawn from the item's own stream."""
    return pick(r, ASK_POLICY[clause["family"]]).format(**clause["combo"])
FILL_SUBJECT = ["The railway", "The assistant", "Staff at the ticket office", "The booking system",
                "A traveller", "Every booking", "The ticket record", "The conductor", "Ticket staff",
                "The customer service desk", "A group leader", "The refund team", "The journey planner",
                "A railcard holder", "The lost property office", "Every assistant on the platform"]
FILL_VERB = ["keeps a record of", "checks", "confirms", "passes on", "reviews", "sends a copy of",
             "updates", "stores", "logs", "files", "rechecks", "forwards", "notes", "matches", "archives", "flags"]
FILL_OBJECT = ["the booking reference", "the journey details", "any change to the travel date",
               "the number of passengers", "the railcard shown at the gate", "the ticket type chosen at purchase",
               "the service pattern on the day of travel", "the written request", "the refund route used",
               "the assistance notice given", "the seat preference recorded", "the payment method used",
               "the name on the reservation", "the fare band the ticket was bought under",
               "the gate line the traveller used", "the copy of the receipt", "the contact details on the account",
               "the date the change was requested", "the carriage class selected", "the accessibility note on file"]
FILL_COND = ["when the booking is made through the app", "where the request arrives before the cut-off",
             "for journeys that start in the same week", "if the traveller asks for a receipt",
             "when a member of staff makes the change", "unless the booking was made as a group",
             "once the ticket has been validated", "where the conditions above do not say otherwise",
             "if the traveller changes the plan in the app", "when the request is raised at a station counter",
             "where the account was opened before the change", "after the last service of the day has gone",
             "when two bookings share one reference", "until the case has been closed",
             "if the payment is taken twice", "where a second traveller is named"]

FILL_SHAPES = ["{s} {v} {o} {c}.", "{c_cap}, {s_low} {v} {o}.", "Records of {o} are kept {c}.",
               "{s} {v} {o}, {c}.", "{s} {v} {o} only {c}."]


NON_CASE_TOPICS = [
    "what is the charge for carrying a drone on a train?",
    "does the railway run a ferry transfer from the station quay?",
    "what is the parking charge at the station car park?",
    "can a passenger claim a meal voucher for a delayed journey?",
    "what is the fare for a hoverboard?",
    "does the railway offer a theatre ticket bundle?",
    "is there a discount for passengers who arrive by taxi?",
    "what is the coach replacement fee in Scotland?",
]
NON_CASE_WORDS = ["drone", "ferry", "parking", "meal voucher", "hoverboard", "theatre", "taxi", "coach"]

CONV_TOPICS = ["Is there a buffet on the {line} Line?", "What time does the first night service run on the {line} Line?",
               "Do you know if the {line} Line has step-free access at every stop?",
               "Can I see the luggage rules for the {line} Line?", "Is the quiet carriage on the {line} Line near the front?"]
ALL_FILL = []

TOOL_CORE = ["search_journeys", "quote_fare", "book_ticket", "request_refund", "claim_delay_compensation", "book_assistance"]
TOOL_GROWTH = ["reserve_seat", "book_bike_space", "quote_season_ticket", "book_group", "report_lost_property", "set_alert"]
TOOL_SIBLING = ["quote_group_fare", "refund_status", "cancel_booking", "change_booking", "get_booking", "list_bookings",
                "check_seat_availability", "refund_quote", "claim_status", "assistance_status",
                "update_traveller_profile", "quote_season_fare"]
# What a traveller wants done, without naming the tool. Each request also restates its arguments in words.
TOOL_GOAL = {
    "search_journeys": "find me train options", "quote_fare": "work out what the fare comes to",
    "book_ticket": "reserve the journey I picked and issue the tickets", "request_refund": "put in a refund request",
    "claim_delay_compensation": "claim money back for a late train", "book_assistance": "arrange help at the station",
    "reserve_seat": "hold a seat on the service", "book_bike_space": "reserve room for my bicycle",
    "quote_season_ticket": "price a season ticket", "book_group": "set up a group booking",
    "report_lost_property": "report something I left on board", "set_alert": "set up an alert for my journey",
    "quote_group_fare": "price the fare for my party", "refund_status": "check where my refund has got to",
    "cancel_booking": "cancel the booking", "change_booking": "alter my booking",
    "get_booking": "look up my booking", "list_bookings": "show me my bookings",
    "check_seat_availability": "see whether seats are still free", "refund_quote": "tell me what a refund would return",
    "claim_status": "say how my claim is getting on", "assistance_status": "tell me whether my help is confirmed",
    "update_traveller_profile": "update the details on my traveller profile", "quote_season_fare": "tell me the season fare",
}
REQUEST_FRAMES = ["Could you {goal}? {args}.", "I'd like you to {goal}. {args}.", "{args}. Please {goal}.",
                  "Help me {goal}. {args}.", "{args}. I need to {goal}, so go ahead."]


def arg_words(a, v, names):
    name = names.get(v, v)
    words = {"origin": f"leaving from {name}", "destination": f"going to {name}", "station": f"at {name}",
             "date": f"on {v}", "new_date": f"moved to {v}", "traveller_id": f"traveller reference {v}",
             "booking_ref": f"booking reference {v}", "claim_ref": f"claim reference {v}",
             "railcard": f"railcard {v}", "ticket_class": f"{v} class", "mode": f"help with {v}",
             "seat_preference": f"a {v} seat", "bikes": f"{v} bicycles", "months": f"a {v}-month term",
             "delay_minutes": f"a delay of {v} minutes", "item": f"a lost {v}", "field": f"the {v} setting",
             "value": f"set to {v}"}
    if a == "passengers":
        return f"for {v} {'person' if v == 1 else 'people'}"
    return words.get(a, f"{a.replace('_', ' ')} {v}")


def tool_request(r, tool, args, names):
    """A request for one tool call: the goal in a traveller's words, the arguments in words."""
    parts = [arg_words(a, v, names) for a, v in args.items()]
    text = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    return pick(r, REQUEST_FRAMES).format(goal=TOOL_GOAL[tool], args=text[0].upper() + text[1:])
TOOL_GENERATED_DEPTS = ["facilities", "stores", "payroll", "fleet", "training", "catering"]
TOOL_GENERATED_OPS = ["list_requests", "get_request", "create_request", "update_request"]


def rng(label):
    """A Generator for one table, spawned from SEED and the label's SHA-256."""
    digest = hashlib.sha256(label.encode("ascii")).digest()
    key = (int.from_bytes(digest[:4], "big"), int.from_bytes(digest[4:8], "big"))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(SEED, spawn_key=key)))


def pick(r, items):
    return items[int(r.integers(len(items)))]


def iso(d):
    return d.isoformat()


def cap(text):
    return text[0].upper() + text[1:]


def expand(grid):
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def network():
    stations = [{"station_id": f"st-{i + 1:03d}", "name": name, "line": LINES[i // 8]}
                for i, name in enumerate(STATION_NAMES)]
    lines = [{"line": line, "name": f"{line} Line",
              "stations": [s["station_id"] for s in stations if s["line"] == line],
              "patterns": {p: f"{line.lower()}-{p}" for p in PATTERNS}} for line in LINES]
    return {"stations": stations, "lines": lines}


def timetable(net, params):
    r = rng("railway/timetable")
    days = {}
    for k in range(params["days"]):
        d = TIMETABLE_START + timedelta(days=k)
        weekend = d.weekday() >= 5
        per_day = {}
        for line in LINES:
            headway = int(pick(r, [30, 40, 60]))
            day_times = []
            minute = 6 * 60
            while minute < 22 * 60 - (10 if weekend else 0):
                day_times.append(minute + int(r.integers(0, 5)))
                minute += headway * (2 if weekend else 1)
            night_times = [23 * 60 + 15 + 60 * i + int(r.integers(0, 5)) for i in range(3)]
            per_day[f"{line.lower()}-day"] = sorted(f"{(t // 60) % 24:02d}:{t % 60:02d}" for t in day_times)
            per_day[f"{line.lower()}-night"] = sorted(f"{(t // 60) % 24:02d}:{t % 60:02d}" for t in night_times)
        days[iso(d)] = per_day
    return days


def build_clauses(params):
    """The base tariff: clause structure and values, before any amendment."""
    r_sel = rng("railway/tariff/select")
    r_val = rng("railway/tariff/values")
    r_txt = rng("railway/tariff/text")
    clauses = []
    for part in sorted(PART_NAMES):
        combos = [(f, combo) for f in FAMILIES if f["part"] == part for combo in expand(f["grid"])]
        forced = [c for c in combos if c[0].get("forced")]
        rest = [c for c in combos if not c[0].get("forced")]
        need = PART_COUNTS[part] - len(forced)
        picked = sorted(int(i) for i in r_sel.choice(len(rest), size=need, replace=False))
        chosen = forced + [rest[i] for i in picked]
        chosen = [chosen[i] for i in r_sel.permutation(len(chosen))]
        for n, (f, combo) in enumerate(chosen, start=1):
            clauses.append(make_clause(part, n, f, combo, r_val, r_txt))
    return clauses


def draw_value(f, r):
    if f["kind"] == "yesno":
        return "yes" if r.random() < 0.6 else "no"
    step = f.get("step", 1)
    options = list(range(f["lo"], f["hi"] + 1, step))
    return options[int(r.integers(len(options)))]


def make_clause(part, n, f, combo, r_val, r_txt):
    subj = f["subj"].format(**combo)
    fills = []
    for _ in range(int(r_txt.integers(4, 9))):
        s, v = pick(r_txt, FILL_SUBJECT), pick(r_txt, FILL_VERB)
        o, c = pick(r_txt, FILL_OBJECT), pick(r_txt, FILL_COND)
        shape = int(r_txt.integers(len(FILL_SHAPES)))
        fills.append(FILL_SHAPES[shape].format(s=s, v=v, o=o, c=c, c_cap=cap(c), s_low=s[0].lower() + s[1:]))
    return {"part": part, "n": n, "family": f["key"], "kind": f["kind"], "unit": f.get("unit", ""),
            "subject": subj, "combo": dict(combo), "value": draw_value(f, r_val), "lead": int(r_txt.integers(3)),
            "fills": fills}


def render_value(kind, value, unit):
    if kind == "gbp":
        return f"GBP {value // 100}.{value % 100:02d}"
    if kind == "pct":
        return f"{value} per cent"
    if kind == "yesno":
        return "permitted" if value == "yes" else "not permitted"
    return f"{value} {unit}" if unit else f"{value}"


def answer_of(kind, value):
    if kind == "gbp":
        return f"{value // 100}.{value % 100:02d}"
    return str(value)


def clause_text(c):
    s = c["subject"]
    if c["kind"] == "yesno":
        template = LEAD_YESNO[c["lead"]]
        v = render_value("yesno", c["value"], "")
    else:
        template = LEAD_NUMBER[c["lead"]]
        v = render_value(c["kind"], c["value"], c["unit"])
    lead = template.format(s=s, S=cap(s), v=v)
    return " ".join([lead] + c["fills"])


def amend(base, r, count):
    """Return the 2027-07 values: `count` clauses change value, the rest are carried over."""
    chosen = {int(i) for i in r.choice(len(base), size=count, replace=False)}
    out = []
    for i, c in enumerate(base):
        new = dict(c)
        if i in chosen:
            f = FAMILY[c["family"]]
            if c["kind"] == "yesno":
                new["value"] = "no" if c["value"] == "yes" else "yes"
            else:
                step = f.get("step", 1)
                for _ in range(20):
                    candidate = c["value"] + step * int(pick(r, [-3, -2, -1, 1, 2, 3]))
                    if f["lo"] <= candidate <= f["hi"]:
                        new["value"] = candidate
                        break
        out.append(new)
    return out, sorted(chosen)


def tariff(params):
    """Both versions: the same clause IDs; `amended` clauses change value in 2027-07."""
    base = build_clauses(params)
    changed_rows, changed = amend(base, rng("railway/tariff/amend"), params["amended"])
    rows_by_version = {}
    for (version, start), source in zip(TARIFF_VERSIONS, (base, changed_rows)):
        rows_by_version[version] = [
            {"id": f"{c['part']}.{c['n']}", "part": c["part"], "family": c["family"], "subject": c["subject"],
             "combo": c["combo"], "kind": c["kind"], "value": c["value"], "answer": c["value"] if c["kind"] == "yesno" else answer_of(c["kind"], c["value"]),
             "version": version, "effective": iso(start), "text": clause_text(c)} for c in source]
    amended_ids = [f"{base[i]['part']}.{base[i]['n']}" for i in changed]
    return rows_by_version, amended_ids


def render_tariff(version, clauses, start):
    lines = [f"{RAILWAY} conditions of carriage and fares. {version}, in force from {iso(start)}.", ""]
    for part in sorted(PART_NAMES):
        lines.append(f"Part {part}: {PART_NAMES[part]}")
        lines.append("")
        for c in clauses:
            if c["part"] == part:
                lines.append(f"{c['id']} | {version} | in force from {c['effective']}")
                lines.append(c["text"])
                lines.append("")
    return "\n".join(lines)


def tool_schema(props, required):
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


PROP = {
    "traveller_id": {"type": "string", "pattern": "^t-[0-9]{5}$"},
    "station": {"type": "string", "pattern": "^st-[0-9]{3}$"},
    "origin": {"type": "string", "pattern": "^st-[0-9]{3}$"},
    "destination": {"type": "string", "pattern": "^st-[0-9]{3}$"},
    "date": {"type": "string", "format": "date"},
    "new_date": {"type": "string", "format": "date"},
    "passengers": {"type": "integer", "minimum": 1, "maximum": 9},
    "booking_ref": {"type": "string", "pattern": "^bk-[0-9]{6}$"},
    "claim_ref": {"type": "string", "pattern": "^cl-[0-9]{6}$"},
    "ticket_class": {"type": "string", "enum": ["standard", "first"]},
    "railcard": {"type": "string", "enum": ["none"] + CARDS},
    "mode": {"type": "string", "enum": MODES},
    "seat_preference": {"type": "string", "enum": SEAT_KINDS},
    "bikes": {"type": "integer", "minimum": 1, "maximum": 4},
    "months": {"type": "integer", "enum": [1, 3, 12]},
    "delay_minutes": {"type": "integer", "minimum": 0, "maximum": 300},
    "item": {"type": "string", "maxLength": 80},
    "field": {"type": "string", "enum": ["seat_preference", "quiet_carriage", "bike_space", "railcard"]},
    "value": {"type": "string", "maxLength": 40},
    "reference": {"type": "string", "maxLength": 40},
    "status": {"type": "string", "enum": ["open", "closed", "pending"]},
}
CASE_TOOL_ARGS = {
    "search_journeys": ["origin", "destination", "date", "passengers"],
    "quote_fare": ["origin", "destination", "date", "passengers", "railcard"],
    "book_ticket": ["traveller_id", "origin", "destination", "date", "passengers", "ticket_class"],
    "request_refund": ["traveller_id", "booking_ref"],
    "claim_delay_compensation": ["traveller_id", "booking_ref", "delay_minutes"],
    "book_assistance": ["traveller_id", "station", "date", "mode"],
    "reserve_seat": ["traveller_id", "booking_ref", "seat_preference"],
    "book_bike_space": ["traveller_id", "booking_ref", "bikes"],
    "quote_season_ticket": ["traveller_id", "origin", "destination", "months"],
    "book_group": ["traveller_id", "origin", "destination", "date", "passengers"],
    "report_lost_property": ["traveller_id", "station", "date", "item"],
    "set_alert": ["traveller_id", "origin", "destination", "date", "delay_minutes"],
    "quote_group_fare": ["origin", "destination", "date", "passengers"],
    "refund_status": ["booking_ref"],
    "cancel_booking": ["traveller_id", "booking_ref"],
    "change_booking": ["booking_ref", "new_date"],
    "get_booking": ["booking_ref"],
    "list_bookings": ["traveller_id"],
    "check_seat_availability": ["origin", "destination", "date", "passengers"],
    "refund_quote": ["booking_ref"],
    "claim_status": ["claim_ref"],
    "assistance_status": ["traveller_id", "date"],
    "update_traveller_profile": ["traveller_id", "field", "value"],
    "quote_season_fare": ["origin", "destination", "months"],
}
CASE_TOOL_DESC = {
    "search_journeys": "Returns up to ten journey options between two stations on a date, with times, changes, fare classes and step-free flags.",
    "quote_fare": "Returns the fare quote for a journey, with each fare class and the railcard discount applied.",
    "book_ticket": "Returns a booking reference and the ticket IDs for a journey the traveller has chosen.",
    "request_refund": "Returns the refund request ID and the amount the railway will refund for a booking.",
    "claim_delay_compensation": "Returns the claim reference and the compensation amount for a delay on a booking.",
    "book_assistance": "Returns the assistance reference and the time the assistance team will meet the traveller.",
    "reserve_seat": "Returns the seat numbers reserved on a booking, with the seat preference applied.",
    "book_bike_space": "Returns the bicycle reservation references for a booking on the chosen service.",
    "quote_season_ticket": "Returns the season ticket price for a route and period, with renewal terms.",
    "book_group": "Returns a group booking reference and the number of places held.",
    "report_lost_property": "Returns the lost property reference for an item left on a train or at a station.",
    "set_alert": "Returns the alert ID and the service the traveller will be told about if it is delayed.",
    "quote_group_fare": "Returns the group fare quote for a party travelling together on one journey.",
    "refund_status": "Returns the current status of an existing refund request for a booking.",
    "cancel_booking": "Returns the cancellation result for a booking and the refund amount it creates.",
    "change_booking": "Returns the revised booking with its new travel date and any fare difference.",
    "get_booking": "Returns the full record of one booking, including its tickets and seat numbers.",
    "list_bookings": "Returns the bookings held for a traveller, most recent first.",
    "check_seat_availability": "Returns the seats left in each class for each service on a route and date.",
    "refund_quote": "Returns the refund amount a booking would receive if the traveller asked for one now.",
    "claim_status": "Returns the status and the decision date of a delay compensation claim.",
    "assistance_status": "Returns the assistance bookings for a traveller on a date and whether they are confirmed.",
    "update_traveller_profile": "Returns the traveller profile after one preference has been changed.",
    "quote_season_fare": "Returns the season ticket price for a route and a number of months.",
}


def generated_tools():
    out = []
    for dept in TOOL_GENERATED_DEPTS:
        for op in TOOL_GENERATED_OPS:
            name = f"{dept}_{op}"
            out.append((name, f"Returns the {dept} department's requests from a fictional generic organisation, as set by {op.replace('_', ' ')}.",
                        tool_schema({"reference": PROP["reference"], "status": PROP["status"]}, ["reference"])))
    return out


def catalogue():
    tiers = [(n, "core") for n in TOOL_CORE] + [(n, "growth") for n in TOOL_GROWTH] + \
            [(n, "sibling") for n in TOOL_SIBLING]
    tools = []
    for name, tier in tiers:
        tools.append({"name": name, "tier": tier, "description": CASE_TOOL_DESC[name],
                      "parameters": tool_schema({a: PROP[a] for a in CASE_TOOL_ARGS[name]}, CASE_TOOL_ARGS[name])})
    for name, desc, schema in generated_tools():
        tools.append({"name": name, "tier": "generated", "description": desc, "parameters": schema})
    by_size = {6: TOOL_CORE, 12: TOOL_CORE + TOOL_GROWTH, 24: TOOL_CORE + TOOL_GROWTH + TOOL_SIBLING,
               48: TOOL_CORE + TOOL_GROWTH + TOOL_SIBLING + [t[0] for t in generated_tools()]}
    return tools, by_size


def travellers(params):
    r = rng("railway/travellers")
    rows = []
    stepfree = set(int(i) for i in r.choice(params["count"], size=params["step_free"], replace=False))
    for i in range(params["count"]):
        card = pick(r, ["none", "none", "young", "adult", "senior"])
        band = CARD_BAND[card] if card != "none" else pick(r, list(CARD_BAND.values()))
        row = {"traveller_id": f"t-{i + 1:05d}", "railcard": card, "age_band": band,
               "seat": pick(r, SEAT_KINDS), "quiet_carriage": bool(r.random() < 0.3),
               "bike_space": bool(r.random() < 0.1),
               "home_station": f"st-{int(r.integers(1, 41)):03d}"}
        if i in stepfree:
            row["step_free_access"] = bool(r.random() < 0.8)
        rows.append(row)
    return rows


def journey_result(r, origin, destination, day, passengers):
    options = []
    for k in range(10):
        dep = 6 * 60 + int(r.integers(0, 16 * 60))
        dur = int(r.integers(25, 150))
        options.append({
            "option_id": f"op-{int(r.integers(10000, 99999))}",
            "departs": f"{dep // 60:02d}:{dep % 60:02d}",
            "arrives": f"{((dep + dur) // 60) % 24:02d}:{(dep + dur) % 60:02d}",
            "changes": int(r.integers(0, 3)),
            "fare_classes": ["standard", "first"] if r.random() < 0.6 else ["standard"],
            "step_free": bool(r.random() < 0.8),
            "seats_available": int(r.integers(0, 120)),
            "ticket_ids": [f"tk-{int(r.integers(100000, 999999))}" for _ in range(passengers)],
        })
    options.sort(key=lambda o: (o["departs"], o["option_id"]))
    return {"origin": origin, "destination": destination, "date": day, "passengers": passengers, "options": options}


FACT_LABEL = {"date": "travel date", "party_size": "number of passengers", "origin": "departure station ID",
              "destination": "arrival station ID", "class": "ticket class", "railcard": "railcard"}
FACT_TYPE = {"date": "iso", "party_size": "int", "origin": "id", "destination": "id", "class": "word", "railcard": "word"}


def conversation(r, cid, traveller, target_turns):
    window_days = (TIMETABLE_START, TIMETABLE_START + timedelta(days=TIMETABLE_DAYS - 1))
    span = (window_days[1] - window_days[0]).days + 1
    state = {"date": iso(window_days[0] + timedelta(days=int(r.integers(span)))),
             "party_size": int(r.integers(1, 5)),
             "origin": f"st-{int(r.integers(1, 41)):03d}", "destination": f"st-{int(r.integers(1, 41)):03d}",
             "class": pick(r, ["standard", "first"]), "railcard": traveller["railcard"]}
    if state["destination"] == state["origin"]:
        state["destination"] = "st-040" if state["origin"] != "st-040" else "st-001"
    name = {s["station_id"]: s["name"] for s in network()["stations"]}
    records = [{"role": "user", "text": f"Hi, I need a train from {name[state['origin']]} to {name[state['destination']]} "
                f"on {state['date']} for {state['party_size']} {'person' if state['party_size'] == 1 else 'people'}.",
                "state": dict(state)}]
    while len(records) < target_turns - 1:
        remaining = target_turns - 1 - len(records)
        event = pick(r, ["change", "change", "restate", "unrelated", "search", "search"])
        if event == "search" and remaining >= 3:
            records.append({"role": "user", "text": "Can you search for trains with those details?", "state": dict(state)})
            args = {"origin": state["origin"], "destination": state["destination"], "date": state["date"],
                    "passengers": state["party_size"]}
            result = journey_result(r, state["origin"], state["destination"], state["date"], state["party_size"])
            records.append({"role": "assistant", "text": "", "tool_call": {"name": "search_journeys", "arguments": args}})
            records.append({"role": "tool", "text": json.dumps(result, sort_keys=True, separators=(",", ":"))})
            if remaining >= 4:
                records.append({"role": "assistant", "text": f"I found {len(result['options'])} options; "
                                f"the first leaves at {result['options'][0]['departs']}."})
            continue
        if event == "change":
            fact = pick(r, ["date", "party_size", "destination", "origin", "class", "railcard"])
            if fact == "date":
                state["date"] = iso(window_days[0] + timedelta(days=int(r.integers(span))))
                text = f"Could we make it {state['date']} instead?"
            elif fact == "party_size":
                state["party_size"] = int(r.integers(1, 7))
                text = f"Make that {state['party_size']} of us, please."
            elif fact in ("origin", "destination"):
                state[fact] = f"st-{int(r.integers(1, 41)):03d}"
                text = f"Change the {fact} to {name[state[fact]]}."
            elif fact == "class":
                state["class"] = "first" if state["class"] == "standard" else "standard"
                text = f"Please switch to {state['class']} class."
            else:
                state["railcard"] = pick(r, ["none"] + CARDS)
                text = f"My railcard is now {state['railcard']}."
            records.append({"role": "user", "text": text, "state": dict(state)})
            records.append({"role": "assistant", "text": "Noted, I have updated the search."})
        elif event == "restate":
            records.append({"role": "user", "text": f"Still {state['party_size']} of us, from {name[state['origin']]}.",
                            "state": dict(state)})
            records.append({"role": "assistant", "text": "Thank you, that matches what I have."})
        else:
            records.append({"role": "user", "text": pick(r, CONV_TOPICS).format(line=pick(r, LINES)), "state": dict(state)})
            records.append({"role": "assistant", "text": "I can answer that from the line information."})
    records = records[: target_turns - 1]
    fact = pick(r, list(FACT_TYPE))
    question = f"Before I book, what is the {FACT_LABEL[fact]} now?"
    records.append({"role": "user", "text": question, "state": dict(state), "asks": fact})
    return {"conversation_id": cid, "traveller_id": traveller["traveller_id"], "turns": records,
            "answer": str(state[fact]), "fact": fact, "answer_type": FACT_TYPE[fact]}


def memory_sessions(r, travellers_idx, item_id):
    kind = pick(r, ["seat", "home_station", "railcard", "bike_space"])
    count = int(r.integers(3, 6))
    sessions = []
    value = None
    changed = bool(r.random() < 0.33)
    stated_in = 1
    for s in range(1, count + 1):
        turns = []
        if s == 1:
            if kind == "seat":
                value = pick(r, SEAT_KINDS)
                turns.append(("user", f"I always pick a {value} seat."))
            elif kind == "home_station":
                value = f"st-{int(r.integers(1, 41)):03d}"
                turns.append(("user", f"My home station is {dict((x['station_id'], x['name']) for x in network()['stations'])[value]}."))
            elif kind == "railcard":
                value = pick(r, CARDS)
                turns.append(("user", f"I hold a {value} railcard."))
            else:
                value = "yes"
                turns.append(("user", "I usually travel with a bicycle."))
        elif s == 2 and changed:
            if kind == "seat":
                value = "aisle" if value == "window" else "window"
                turns.append(("user", f"From now on I want a {value} seat."))
            elif kind == "home_station":
                value = f"st-{int(r.integers(1, 41)):03d}"
                turns.append(("user", f"I have moved; my home station is now {dict((x['station_id'], x['name']) for x in network()['stations'])[value]}."))
            elif kind == "railcard":
                value = pick(r, [c for c in CARDS if c != value])
                turns.append(("user", f"My railcard has changed to a {value} railcard."))
            else:
                value = "no"
                turns.append(("user", "I no longer travel with a bicycle."))
            stated_in = s
        else:
            turns.append(("user", pick(r, ["Any delays on the Wrenhill Line today?", "Thanks, that is all for now.",
                                           "What is the luggage allowance on the Tollmere Line?"])))
        for role, text in turns:
            sessions.append({"session": s, "role": role, "text": text})
        sessions.append({"session": s, "role": "assistant", "text": "Noted."})
    questions = {"seat": ("Which seat type do I usually prefer? Answer window or aisle.", "word"),
                 "home_station": ("What is my home station ID?", "id"),
                 "railcard": ("Which railcard do I hold? Answer none, young, adult or senior.", "word"),
                 "bike_space": ("Do I usually travel with a bicycle? Answer yes or no.", "word")}
    question, answer_type = questions[kind]
    return {"item_id": item_id, "kind": kind, "sessions": sessions, "question": question,
            "answer": value if kind != "railcard" or value else "none", "answer_type": answer_type,
            "stated_in_session": stated_in, "session_count": count}


def items_policy(clauses_by_version, p):
    """Policy items. Each answer is read from the clause(s) in the version in force on the asked date."""
    r = rng("railway/tasks/policy")
    old, new = (clauses_by_version[v] for v, _ in TARIFF_VERSIONS)
    start, end = QUESTION_WINDOW
    span = (end - start).days + 1
    amend_offset = (TARIFF_VERSIONS[1][1] - start).days

    def version_index(d):
        return 1 if d >= TARIFF_VERSIONS[1][1] else 0

    def pick_date(amended):
        if amended and r.random() < 0.5:
            return start + timedelta(days=int(amend_offset + r.integers(span - amend_offset)))
        return start + timedelta(days=int(r.integers(span)))

    def compare(clauses, i, j, fam):
        a, b = clauses[i], clauses[j]
        if fam == "rc_discount":
            return "yes" if a["value"] > b["value"] else "no"
        return "yes" if a["value"] < b["value"] else "no"

    shapes = ["declined"] * p["declined"] + ["compare"] * p["compare"] + ["clause_id"] * p["clause_id"]
    shapes += ["single"] * (p["policy"] - len(shapes))
    out = []
    for n, shape in enumerate([shapes[int(i)] for i in r.permutation(len(shapes))]):
        if shape == "declined":
            asked = pick_date(False)
            out.append({"shape": shape, "asked_on": iso(asked), "question": pick(r, NON_CASE_TOPICS),
                        "answer": DECLINED, "answer_type": "declined", "gold_clauses": [], "amendment_dependent": False})
            continue
        if shape == "compare":
            fam = pick(r, ["rc_discount", "delay_day"])
            members = [i for i, c in enumerate(old) if c["family"] == fam]
            if fam == "delay_day":
                line = lambda c: c["subject"].split(" of the ")[1].split(" Line")[0]
                night = {line(c): j for j, c in enumerate(old) if c["family"] == "delay_night"}
                pairs = [(i, night[line(old[i])]) for i in members]
            else:
                pairs = [(i, j) for i in members for j in members if i < j]
            while True:
                i, j = pairs[int(r.integers(len(pairs)))]
                if old[i]["value"] != old[j]["value"]:
                    break
            amended = old[i]["value"] != new[i]["value"] or old[j]["value"] != new[j]["value"]
            asked = pick_date(amended)
            answers = [compare(v, i, j, fam) for v in (old, new)]
            if fam == "rc_discount":
                band = lambda c: c["subject"].split("aged ")[1]
                question = f"is the railcard discount for passengers aged {band(old[i])} larger than for passengers aged {band(old[j])}?"
            else:
                question = "is the delay needed for compensation on day services shorter than on night services of the same line?"
            out.append({"shape": shape, "asked_on": iso(asked), "question": question,
                        "answer": answers[version_index(asked)], "answer_type": "yesno",
                        "gold_clauses": [old[i]["id"], old[j]["id"]], "amendment_dependent": answers[0] != answers[1]})
            continue
        idx = int(r.integers(len(old)))
        amended = old[idx]["value"] != new[idx]["value"]
        asked = pick_date(amended)
        c = (old, new)[version_index(asked)][idx]
        # Each item phrases its question from its own stream, so no other item's draw moves.
        phrase = ask_policy(rng(f"railway/tasks/policy/phrase/{n:04d}"), c)
        if shape == "clause_id":
            out.append({"shape": shape, "asked_on": iso(asked), "question": f"in the tariff, which clause answers this: {phrase}",
                        "answer": c["id"], "answer_type": "clause_id", "gold_clauses": [c["id"]],
                        "amendment_dependent": False})
            continue
        question = phrase
        answer_type = "yesno" if c["kind"] == "yesno" else "number"
        answer = c["answer"]
        dependent = old[idx]["answer"] != new[idx]["answer"]
        out.append({"shape": "single", "asked_on": iso(asked), "question": question, "answer": answer,
                    "answer_type": answer_type, "gold_clauses": [c["id"]], "amendment_dependent": dependent})
    for row in out:
        row["kind"] = "policy"
        row["question"] = f"On {row['asked_on']}, {row['question']}"
        row["gold_version"] = TARIFF_VERSIONS[version_index(date.fromisoformat(row["asked_on"]))][0] if row["gold_clauses"] else None
        row["stratum"] = f"{row['answer_type']}/{row['amendment_dependent']}"
    return out


def stratified_split(items, key, counts, r):
    """Labels for train, dev and held-out: each stratum is dealt out in turn, so every split shares its mix."""
    strata = {}
    for idx, it in enumerate(items):
        strata.setdefault(key(it), []).append(idx)
    queues = [[members[int(j)] for j in r.permutation(len(members))] for _, members in sorted(strata.items())]
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    labels = [None] * len(items)
    for pos, idx in enumerate(order):
        labels[idx] = "train" if pos < counts[0] else "dev" if pos < counts[0] + counts[1] else "held-out"
    return labels


def items_tools(params, cat):
    r = rng("railway/tasks/tools")
    pool = TOOL_CORE + TOOL_GROWTH + TOOL_SIBLING
    tiers = {t["name"]: t["tier"] for t in cat}
    names = {s["station_id"]: s["name"] for s in network()["stations"]}
    out = []
    for i in range(params["tools"]):
        tool = pool[i % len(pool)] if i < len(pool) * 4 else pick(r, pool)
        args = {}
        for a in CASE_TOOL_ARGS[tool]:
            if a in ("origin", "destination", "station"):
                args[a] = f"st-{int(r.integers(1, 41)):03d}"
            elif a == "traveller_id":
                args[a] = f"t-{int(r.integers(1, 501)):05d}"
            elif a in ("date", "new_date"):
                args[a] = iso(TIMETABLE_START + timedelta(days=int(r.integers(TIMETABLE_DAYS))))
            elif a == "passengers":
                args[a] = int(r.integers(1, 7))
            elif a == "booking_ref":
                args[a] = f"bk-{int(r.integers(100000, 999999))}"
            elif a == "claim_ref":
                args[a] = f"cl-{int(r.integers(100000, 999999))}"
            elif a == "railcard":
                args[a] = pick(r, ["none"] + CARDS)
            elif a == "ticket_class":
                args[a] = pick(r, ["standard", "first"])
            elif a == "mode":
                args[a] = pick(r, MODES)
            elif a == "seat_preference":
                args[a] = pick(r, SEAT_KINDS)
            elif a == "bikes":
                args[a] = int(r.integers(1, 4))
            elif a == "months":
                args[a] = pick(r, [1, 3, 12])
            elif a == "delay_minutes":
                args[a] = int(r.integers(15, 91))
            elif a == "item":
                args[a] = pick(r, ["green umbrella", "blue rucksack", "phone charger", "folding stick"])
            elif a == "field":
                args[a] = pick(r, ["seat_preference", "quiet_carriage", "bike_space", "railcard"])
            elif a == "value":
                args[a] = pick(r, ["aisle", "window", "yes", "no", "adult"])
            else:
                args[a] = f"ref-{int(r.integers(1000, 9999))}"
        request = tool_request(rng(f"railway/tasks/tools/phrase/{i:04d}"), tool, args, names)
        out.append({"kind": "tools", "request": request,
                    "tool": tool, "arguments": args, "tier": tiers[tool], "stratum": tool})
    return out


def items_history(travellers_list, params):
    r = rng("railway/tasks/history")
    out, convs = [], []
    for i in range(params["history"]):
        traveller = travellers_list[int(r.integers(len(travellers_list)))]
        target = min(120, 10 + int(round(110 * r.beta(1.2, 3.0))))
        conv = conversation(r, f"conv-{i + 1:04d}", traveller, target)
        convs.append(conv)
        out.append({"kind": "history", "conversation_id": conv["conversation_id"], "question": conv["turns"][-1]["text"],
                    "answer": conv["answer"], "answer_type": conv["answer_type"], "fact": conv["fact"],
                    "stratum": conv["fact"], "turns": len(conv["turns"])})
    return out, convs


def items_memory(params):
    r = rng("railway/tasks/memory")
    ids = [int(x) for x in r.choice(500, size=params["memory"], replace=False)]
    out, sessions = [], []
    for i, idx in enumerate(ids):
        item_id = f"memory-{i + 1:04d}"
        rec = memory_sessions(r, idx, item_id)
        rec["traveller_id"] = f"t-{idx + 1:05d}"
        sessions.append(rec)
        out.append({"kind": "memory", "item_id": item_id, "traveller_id": rec["traveller_id"],
                    "question": rec["question"], "answer": rec["answer"], "answer_type": rec["answer_type"],
                    "stated_in_session": rec["stated_in_session"], "session_count": rec["session_count"],
                    "stratum": rec["kind"]})
    return out, sessions


DEFAULTS = {
    "tariff": {"amended": AMENDED_COUNT},
    "tools": {"tools": 120},
    "travellers": {"count": 500, "step_free": 25},
    "items": {"policy": 200, "declined": 20, "compare": 20, "clause_id": 20, "tools": 120, "history": 100, "memory": 60},
    "items_splits": {"policy": (50, 100), "tools": (30, 60), "history": (25, 50), "memory": (15, 30)},
    "timetable": {"days": TIMETABLE_DAYS},
    "conversations": {"history": 100},
}


def merge(params):
    out = {k: dict(v) for k, v in DEFAULTS.items()}
    for k, v in (params or {}).items():
        out.setdefault(k, {}).update(v)
    return out


TOKENIZER_REPO = "Qwen/Qwen3-4B-Instruct-2507"  # the pinned tokenizer; examples/models.toml holds its revision and hash
LONG_CONVERSATION = 8000  # tokens; history conversations at or above this are flagged


def pinned_tokenizer():
    """The pinned Qwen3 tokenizer, read offline from HF_HOME and checked against models.toml by size and SHA-256."""
    home = os.environ.get("HF_HOME")
    if not home:
        raise RuntimeError("HF_HOME is not set: the pinned tokenizer is needed to count conversation tokens")
    models = tomllib.loads((Path(__file__).resolve().parents[1] / "models.toml").read_text(encoding="ascii"))
    entry = next(m for m in models["model"] if m["repo"] == TOKENIZER_REPO)
    path = (Path(home) / "hub" / ("models--" + TOKENIZER_REPO.replace("/", "--")) / "snapshots" / entry["revision"]
            / "tokenizer.json")
    spec = entry["files"]["tokenizer.json"]
    data = path.read_bytes()
    if len(data) != spec["size"] or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise RuntimeError(f"{path} does not match the pinned tokenizer.json")
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def conversation_counts(convs, tok):
    """Tokens in each history conversation, rendered one line per turn as 'role: text'."""
    rows = []
    for c in convs:
        text = "\n".join(f"{t['role']}: {t['text']}" for t in c["turns"])
        n = len(tok.encode(text, add_special_tokens=False).ids)
        rows.append({"conversation_id": c["conversation_id"], "turns": len(c["turns"]), "tokens": n,
                     "over_threshold": n >= LONG_CONVERSATION})
    return rows


def build(params=None):
    """Generate every table in memory: returns {relative path: bytes}."""
    p = merge(params)
    net = network()
    tt = timetable(net, p["timetable"])
    tariffs, amended_ids = tariff(p["tariff"])
    cat, by_size = catalogue()
    trav = travellers(p["travellers"])
    clauses = {v: tariffs[v] for v, _ in TARIFF_VERSIONS}
    policy = items_policy(clauses, p["items"])
    tool_items = items_tools(p["tools"], cat)
    hist_items, convs = items_history(trav, {"history": p["conversations"]["history"]})
    mem_items, sessions = items_memory({"memory": p["items"]["memory"]})

    def splits(items, kind):
        counts = p["items_splits"][kind]
        labels = stratified_split(items, lambda it: it["stratum"], counts, rng(f"railway/split/{kind}"))
        for it, label in zip(items, labels):
            it["split"] = label
        return items

    splits(policy, "policy")
    splits(tool_items, "tools")
    splits(hist_items, "history")
    splits(mem_items, "memory")
    for kind, items in (("policy", policy), ("tools", tool_items), ("history", hist_items), ("memory", mem_items)):
        for n, it in enumerate(items, start=1):
            it["item_id"] = f"{kind}-{n:04d}"
    conv_by_id = {c["conversation_id"]: c for c in convs}
    for it in hist_items:
        conv_by_id[it["conversation_id"]]["item_id"] = it["item_id"]
    for it, sess in zip(mem_items, sessions):
        sess["split"] = it["split"]

    def jl(rows):
        return "".join(json.dumps(r, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n" for r in rows)

    def js(obj):
        return json.dumps(obj, sort_keys=True, ensure_ascii=True, indent=1) + "\n"

    files = {
        "network/stations.json": js(net["stations"]),
        "network/lines.json": js(net["lines"]),
        "timetable/departures.json": js(tt),
        "tools/catalogue.json": js(cat),
        "tools/lists.json": js({str(k): v for k, v in by_size.items()}),
        "travellers/travellers.jsonl": jl(trav),
        "conversations/history.jsonl": jl(convs),
        "conversations/sessions.jsonl": jl(sessions),
        "tasks/policy.jsonl": jl(policy),
        "tasks/tools.jsonl": jl(tool_items),
        "tasks/history.jsonl": jl(hist_items),
        "tasks/memory.jsonl": jl(mem_items),
        "tariff/clauses.jsonl": jl([c for v, _ in TARIFF_VERSIONS for c in clauses[v]]),
    }
    for v, start in TARIFF_VERSIONS:
        files[f"tariff/{v}.txt"] = render_tariff(v, clauses[v], start) + "\n"
    files["tariff/amended.json"] = js(amended_ids)
    counts = conversation_counts(convs, pinned_tokenizer())
    files["conversations/token_counts.json"] = js({"tokenizer": TOKENIZER_REPO, "threshold": LONG_CONVERSATION,
                                                   "over_threshold": sum(r["over_threshold"] for r in counts),
                                                   "conversations": counts})
    files["DATA_CARD.md"] = DATA_CARD
    files["LICENSE"] = LICENSE
    manifest = [{"path": path, "bytes": len(text.encode("ascii")),
                 "sha256": hashlib.sha256(text.encode("ascii")).hexdigest()} for path, text in sorted(files.items())]
    files["MANIFEST.json"] = js({"generator": "examples/lib/world.py", "seed": SEED, "files": manifest})
    return {path: text.encode("ascii") for path, text in files.items()}


LICENSE = ("Data in this folder is licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).\n"
           "Full text: https://creativecommons.org/licenses/by/4.0/legalcode\n"
           "The generator, examples/lib/world.py, is MIT, as the book's code.\n")
DATA_CARD = (f"# {RAILWAY} case data\n\n"
             "Generated by examples/lib/world.py from one seed. Synthetic: no real operator, station, fare, "
             f"traveller or person. The domain {DOMAIN} is reserved. Licence: CC BY 4.0 (see LICENSE).\n\n"
             "Files: network/, timetable/, tariff/ (two versions, 2027-01 and 2027-07), tools/, travellers/, "
             "conversations/ (history and memory sessions; token_counts.json gives each history conversation's tokens under the pinned Qwen3 tokenizer and flags those of 8,000 or more), tasks/ (policy, tools, history, memory; "
             "each item carries its split). MANIFEST.json lists every file with its byte count and SHA-256.\n\n"
             "Re-create the bytes with `python -m lib.world --check`.\n")


def write(outdir=DATA_DIR, params=None):
    files = build(params)
    for path, data in files.items():
        target = Path(outdir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return files


def check(outdir=DATA_DIR, params=None):
    """True when the files on disk are byte-for-byte what the generator makes."""
    files = build(params)
    return all((Path(outdir) / path).read_bytes() == data for path, data in files.items())


if __name__ == "__main__":
    if "--write" in sys.argv:
        written = write()
        print(f"wrote {len(written)} files to {DATA_DIR}")
    else:
        print("match" if check() else "MISMATCH")
