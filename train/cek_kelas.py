import json

with open("train/_annotations.coco.json") as f:
    data = json.load(f)

for cat in data["categories"]:
    print(cat["id"], "->", cat["name"])
