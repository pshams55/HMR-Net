import argparse
import json

UNSEEN = {"airport", "basketballcourt", "groundtrackfield", "windmill"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/coco/dior_trainval.json")
    ap.add_argument("--out", default="data/coco/dior_trainval_seen.json")
    a = ap.parse_args()

    d = json.load(open(a.src))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    assert UNSEEN <= set(cats.values()), sorted(cats.values())
    drop = {x["image_id"] for x in d["annotations"] if cats[x["category_id"]] in UNSEEN}
    d["images"] = [i for i in d["images"] if i["id"] not in drop]
    d["annotations"] = [x for x in d["annotations"] if x["image_id"] not in drop]
    json.dump(d, open(a.out, "w"))
    print(f"seen-class DIOR trainval: {len(d['images'])} images, {len(d['annotations'])} boxes "
          f"({len(drop)} images dropped) -> {a.out}")


if __name__ == "__main__":
    main()
