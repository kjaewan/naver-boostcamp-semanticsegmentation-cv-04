#--------------------------------#
#dataset을 validation와 train으로 분리
#GroupstrafiedKflod
#각 폴드별로 val,train 각각 CSV로 저장
#--------------------------------#



# python native
import os
import json

import argparse

# external library
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

RANDOM_SEED = 21
np.random.seed(RANDOM_SEED)

IMAGE_ROOT = "./data/train/DCM"
LABEL_ROOT = "./data/train/outputs_json"


CLASSES = [
    'finger-1', 'finger-2', 'finger-3', 'finger-4', 'finger-5',
    'finger-6', 'finger-7', 'finger-8', 'finger-9', 'finger-10',
    'finger-11', 'finger-12', 'finger-13', 'finger-14', 'finger-15',
    'finger-16', 'finger-17', 'finger-18', 'finger-19', 'Trapezium',
    'Trapezoid', 'Capitate', 'Hamate', 'Scaphoid', 'Lunate',
    'Triquetrum', 'Pisiform', 'Radius', 'Ulna',
]


CLASS2IND = {v: i for i, v in enumerate(CLASSES)}

IND2CLASS = {v: k for k, v in CLASS2IND.items()}



def _collect_files(root_dir: str, ext: str):
    """
    Collect files deterministically across machines.
    - Sort dirs/files during os.walk
    - '/'로 normalize해줌. -> 근데 어차피 csv로 뽑아주니까 의미 크게 없음
    """
    results = []
    for root, dirs, files in os.walk(root_dir):
        dirs.sort()
        files.sort()
        for fname in files:
            if os.path.splitext(fname)[1].lower() == ext:
                rel = os.path.relpath(os.path.join(root, fname), start=root_dir)
                rel = rel.replace("\\", "/")  # normalize for Windows/Linux
                results.append(rel)
    results = sorted(results)
    return results


def _pair_check(pngs, jsons):
    # Check one-to-one pairing by stem (path without extension)
    png_stems = {os.path.splitext(p)[0] for p in pngs}
    json_stems = {os.path.splitext(j)[0] for j in jsons}

    missing_png = sorted(json_stems - png_stems)
    missing_json = sorted(png_stems - json_stems)

    if missing_png or missing_json:
        msg_parts = []
        if missing_png:
            msg_parts.append(f"[JSON only -> missing PNG] count={len(missing_png)} examples={missing_png[:10]}")
        if missing_json:
            msg_parts.append(f"[PNG only -> missing JSON] count={len(missing_json)} examples={missing_json[:10]}")
        raise ValueError("File pair mismatch:\n" + "\n".join(msg_parts))



def make_split_file(out_path: str, fold: int = 0, n_splits: int = 5):
    """
    Create split file (csv or json).
    fold: which fold to use as validation
    n_splits=5 -> validation ~20%
    """

    pngs = _collect_files(IMAGE_ROOT, ".png")
    jsons = _collect_files(LABEL_ROOT, ".json")

    print(f"인식된 이미지 개수: {len(pngs)}")
    print(f"인식된 json 개수: {len(jsons)}")

    if len(pngs) == 0:
        raise FileNotFoundError(
            f"No .png files found under IMAGE_ROOT='{IMAGE_ROOT}'. Check the path and file extensions."
        )
    if len(jsons) == 0: 
        raise FileNotFoundError(
            f"No .json files found under LABEL_ROOT='{LABEL_ROOT}'. Check the path and file extensions."
        )

    _pair_check(pngs, jsons)

    #pngs.sort()
    #jsons.sort()

    # Make aligned pairs (image_rel, label_rel)
    json_map = {os.path.splitext(j)[0]: j for j in jsons}
    image_rels = []
    label_rels = []
    groups = []

    for img in pngs:
        stem = os.path.splitext(img)[0] #확장자 제거
        image_rels.append(img)
        label_rels.append(json_map[stem])
        groups.append(os.path.dirname(img))  # group by folder (e.g., ID004)

    image_rels = np.array(image_rels)
    label_rels = np.array(label_rels)
    groups = np.array(groups)

    ys = np.zeros(len(image_rels), dtype=np.int64)  # dummy labels
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(image_rels, ys, groups))


    def save_df_for_fold(fold_i: int, out_path_i: str):
        df = pd.DataFrame({
            "image_rel": image_rels,
            "label_rel": label_rels,
            "group": groups,
        })
        df["split"] = "train"
        _, valid_idx = splits[fold_i]
        df.loc[valid_idx, "split"] = "valid"

        os.makedirs(os.path.dirname(out_path_i) or ".", exist_ok=True)
        if out_path_i.lower().endswith(".json"):
            records = df.to_dict(orient="records")
            with open(out_path_i, "w") as f:
                json.dump(records, f, indent=2)
        else:
            df.to_csv(out_path_i, index=False)

        print(f"Saved: {out_path_i} | train={(df['split']=='train').sum()} valid={(df['split']=='valid').sum()}")

        #검증코드
        print("\n[Train] first few filenames/labelnames:")
        tr = df[df["split"] == "train"].head(10)
        for i, row in enumerate(tr.itertuples(index=False)):
            print(f"{i:02d} | img: {row.image_rel} | json: {row.label_rel}")

        print("\n[Valid] first few filenames/labelnames:")
        va = df[df["split"] == "valid"].head(10)
        for i, row in enumerate(va.itertuples(index=False)):
            print(f"{i:02d} | img: {row.image_rel} | json: {row.label_rel}")


    if fold == -1:
        # Save all folds: split_fold0.csv ... split_fold4.csv
        base, ext = os.path.splitext(out_path)
        for fold_i in range(n_splits):
            print(f"{fold_i}번째 fold\n")
            out_path_i = f"{base}_fold{fold_i}{ext}"
            save_df_for_fold(fold_i, out_path_i)
        return
    else:
        # Save only one fold (original behavior)
        if fold < 0 or fold >= n_splits:
            raise ValueError(f"Invalid fold={fold}. Must be in [0, {n_splits-1}] or -1 for all folds.")
        save_df_for_fold(fold, out_path)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="./data/splits/split.csv", help="output csv or json path")
    parser.add_argument("--fold", type=int, default=-1, help="fold index for validation")
    parser.add_argument("--n_splits", type=int, default=5)
    args = parser.parse_args()

    make_split_file(out_path=args.out, fold=args.fold, n_splits=args.n_splits)