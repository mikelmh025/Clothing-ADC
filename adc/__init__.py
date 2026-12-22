"""Clothing-ADC research tools."""

CLASSES = (
    "Sweater",
    "Windbreaker",
    "T-shirt",
    "Shirt",
    "Knitwear",
    "Hoodie",
    "Jacket",
    "Suit",
    "Shawl",
    "Dress",
    "Vest",
    "Underwear",
)
FIELDS = ["id", "class", "color", "material", "pattern"]
SPLITS = ("train", "validation", "test")
COUNTS = (1025044, 27078, 24616)


def require(condition, message):
    if not condition:
        raise ValueError(message)
