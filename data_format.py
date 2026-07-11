"""Expected JSONL schemas used by prepare.py and train.py."""

ITEM_EXAMPLE = {
    "item_id": 1,
    "text": "title, category, attributes and description",
    "image": "/absolute/path/to/item_1.jpg",
}

INTERACTION_EXAMPLE = {
    "user_id": 0,
    "items": [1, 8, 3, 21, 9],
}

