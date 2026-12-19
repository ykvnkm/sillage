"""Which molecules stand behind a perfume note that is not a natural extract.

Half of a note pyramid is not extracted from anything: "amber", "peony" and "leather"
are accords built from single compounds. There is no composition to look up, so a note
is linked to molecules that somebody described with that very word. The describing is
done by patents and public databases; OpenScent keeps the quote behind each record, and
every quote listed here was read by hand. Some records pin a quote to the wrong one of
two compounds it mentions, which is why the list is of records and not of search words.

The links are weaker than a measured composition, and `LinkKind` says how much weaker.
"""

from __future__ import annotations

from enum import StrEnum


class LinkKind(StrEnum):
    """How we know that the molecule belongs to the note, strongest first."""

    COMPOSITION = "composition"
    """Measured shares in the perfumery material or its plant."""

    PROFILE = "profile"
    """Measured shares in the scent of the real flower or fruit an accord imitates."""

    COMPOUND = "compound"
    """The note is a single compound under its trade or common name."""

    SMELL = "smell"
    """The molecule is described with the name of the note."""

    CONSTITUENT = "constituent"
    """Found in the material, share unknown."""

    BROAD = "broad"
    """The molecule is described with a wider word: orchid -> floral."""


# Note -> compound it is sold as. Trade names of undisclosed blends are left out.
COMPOUND_NOTES: dict[str, str] = {
    "Ambroxan": "Ambroxide",
    "Ambrofix": "Ambroxide",
    "Cetalox": "Ambroxide",
    "Ambergris": "Ambroxide",
    "Cashmeran": "Cashmeran",
    "Cashmere Wood": "Cashmeran",
    "Hedione": "Hedione",
    "Calone": "Calone",
    "Ambrettolide": "Ambrettolide",
    "Ambrocenide": "Ambrocenide",
    "Ambermax": "Ambermax",
    "Muscone": "Muscone",
    "Muscenone": "Muscenone",
    "Safraleine": "Safraleine",
    "Indole": "Indole",
    "Coumarin": "Coumarin",
    "Geraniol": "Geraniol",
    "Heliotropin": "Piperonal",
    "Heliotrope": "Piperonal",
    "Civettone": "Civetone",
    "Civet": "Civetone",
}

# Note -> OpenScent tag that means the same thing. Only patent records are used: the
# safety databases describe the smell of industrial chemicals.
SMELL_TAGS: dict[str, str] = {
    "Amber": "amber",
    "Musk": "musk",
    "Aldehydes": "aldehydic",
    "Leather": "leather",
    "Apple": "apple",
    "Pear": "pear",
    "Peach": "peach",
    "Pineapple": "pineapple",
    "Coconut": "coconut",
    "Honey": "honey",
    "Violet": "violet",
    "Tobacco": "tobacco",
    "Smoke": "smoke",
    "Sea Notes": "marine",
    "Aquatic Accord": "watery",
    "Woody notes": "woody",
    "Wood": "woody",
    "Citrus": "citrus",
    "Spice": "spicy",
    "Spicy notes": "spicy",
    "Floral notes": "floral",
    "Fruit": "fruity",
    "Green leaves": "green",
    "Powdery notes": "powdery",
    "Animalic Notes": "animalic",
    "Aromatic Notes": "aromatic",
}

BROAD_TAGS: dict[str, str] = {
    "Amberwood": "amber",
    "White Woods": "woody",
    "Blonde Woods": "woody",
    "Oakwood": "woody",
    "Papyrus": "woody",
    "Palo Santo": "woody",
    "Orchid": "floral",
    "Lily": "floral",
    "White Flowers": "floral",
    "Lotus": "floral",
    "Water Lily": "floral",
    "Frangipani": "floral",
    "Apple Blossom": "floral",
    "Hibiscus": "floral",
    "Blackberry": "berry",
    "Red berries": "berry",
    "Wild berries": "berry",
    "Red currant": "berry",
    "Praline": "nutty",
    "Pistachio": "nutty",
    "Resins": "balsamic",
    "Suede": "leather",
}

# The tag "lily" mixes the flower with lily of the valley; the quoted word tells them apart.
LILY_OF_THE_VALLEY = ("lily of the valley", "lily-of-the-valley", "muguet")

# Note -> (word that must be in the quote, OpenScent evidence ids).
QUOTES: dict[str, tuple[str, tuple[str, ...]]] = {
    "Blackcurrant": (
        "cassis|black ?currant",
        (
            "e5d8947abc36",
            "b5df19489c4e",
            "c411e95a0e3f",
            "69c15e17a7ed",
            "aaef37ba3ab7",
            "303cf06b4e68",
            "5f8df93cebac",
        ),
    ),
    "Ambergris": (
        "ambergris",
        (
            "2e825a8b3048",
            "595499cd9398",
            "db72c926cc41",
            "ace16b3fac82",
            "6174f57484ba",
            "de84a70f6825",
            "6f167726be82",
            "f3228436c174",
        ),
    ),
    "Incense": ("incense", ("78774c2119b0", "2b1535c01ada")),
    "Peony": ("peon", ("04a90a23fc29", "faa37a45776d")),
    "Heliotrope": ("heliotrop", ("a5da372f213b", "577c8f7a74a1")),
    "Hawthorn": ("hawthorn", ("a5da372f213b",)),
    "Caramel": ("caramel", ("2dbed2c5bd1a", "1ab444e1c206", "07a8fa76c681", "b45497d5f982")),
    "Plum": ("plum", ("de7dbb0e87fc", "c411e95a0e3f", "99c9bc408736", "6ff8397c1b16")),
    "Lychee": ("lychee", ("faa37a45776d",)),
    "Tea": ("tea", ("06cc1aa78342", "e175bf471ee9")),
    "Fig": ("fig", ("0572a4989e3c",)),
    "Dates": ("date", ("0572a4989e3c",)),
    "Honeysuckle": ("honeysuckle", ("a83f50cb89bd", "79064732f0ec")),
    "Rum": ("rum", ("9bf97f5f6334", "7564b7fb2739", "2f6c8fcdf95b")),
    "Cognac": ("cognac", ("7709de964c5c",)),
    "Chocolate": (
        "chocolate|cocoa",
        (
            "4a15039ce25f",
            "ad5fad826100",
            "3bab7de494f7",
            "fa06e6e407da",
            "5654be8830bf",
            "20be92c4722f",
            "c1a38f0035e9",
        ),
    ),
    "Strawberry": (
        "strawberry",
        (
            "7e1dfce994de",
            "32c56bb0acc9",
            "43e5b865a744",
            "1b12495ca99e",
            "81dd51e07c3e",
            "b45497d5f982",
        ),
    ),
    "Cherry": (
        "cherry",
        ("080cbe7bcee7", "1dbecdc95675", "f3dc4654ae2f", "3dcb8b932f54", "a4aa29e98bdd"),
    ),
    "Carnation": ("carnation", ("3e9f5d848fd6",)),
    "Mango": ("mango", ("0dbda098db94",)),
    "Passion fruit": ("passion ?fruit", ("0dbda098db94", "924df0ffe0d7")),
    "Raspberry": (
        "raspberr",
        ("556378c2d930", "0ab2b16b9377", "30528509b06a", "254153f2632e"),
    ),
    "Gardenia": (
        "gardenia",
        ("181e116f3474", "6560ad9381f5", "070a7abf4c5d", "7fd141749a10"),
    ),
    "Magnolia": ("magnolia", ("054ea6bc355c",)),
    "Melon": ("melon", ("49ef7fae2098", "16103864da8f", "328a3b32d6f4", "58a5a2855477")),
    "Apricot": (
        "apricot",
        (
            "96060b290485",
            "0ac97dd6f2b5",
            "3d1914a833f3",
            "ad45449ad973",
            "5970881a5c17",
            "6ff8397c1b16",
        ),
    ),
    "Hazelnut": ("hazelnut", ("05bc474635f0",)),
    "Almond": (
        "almond",
        (
            "2832a0856c8e",
            "aa6d2b3dec56",
            "080cbe7bcee7",
            "7ac0a723e154",
            "1dbecdc95675",
            "0c74474c39fa",
            "f3dc4654ae2f",
            "187f4cf1a867",
            "e2de440281e9",
            "3dcb8b932f54",
            "88e90dc2dc08",
            "37257369b8c6",
        ),
    ),
    "Cyclamen": ("cyclamen", ("73ffb3fc6b5e", "be6c8779f137", "37cb9d44c03f", "bfda11f555f0")),
    "Lilac": ("lilac", ("22864d59a164", "0b58bbf80d26", "cd67c4a5dead", "5368df97f17b")),
    "Rhubarb": (
        "rhubarb",
        (
            "04fd71c1aaab",
            "59ae9ccdeb2f",
            "3b389e70b819",
            "3e8aa7e312a7",
            "5af92d788675",
            "215cc3bc6dfb",
            "c8f831a10f0f",
        ),
    ),
    "Banana": ("banana", ("3d9e44666e63",)),
    "Mushroom": (
        "mushroom",
        (
            "46b8778f7fb0",
            "220c89e39352",
            "73e4fbbb459d",
            "dba214cc35a2",
            "88fc92ce3b71",
            "f30fe8e44287",
        ),
    ),
    "Dried Fruits": ("dried fruit", ("12d6eb7c82b9",)),
    "Civet": ("civet", ("e7279df5f70e", "3bcc693c9426", "083d3a782b65")),
    "Cut Grass": (
        "grass",
        ("ac843575f408", "9b36d30a57a7", "930b7f9823b2", "b8adee2b8c45"),
    ),
}
