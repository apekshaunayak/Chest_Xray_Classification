"""Create a reproducible, leakage-checked 70:15:15 train/validation/test split.

Groups NORMAL and PNEUMONIA images by Patient ID (including NIH IDs shared
across classes) and groups same-class visually similar images from
results/similar_images_report.txt into the same split.

NOTE / LIMITATION:
No source metadata exists for COVID images, so COVID patient IDs are NOT
invented. COVID images are only grouped when linked by visual similarity in
similar_images_report.txt; patient-level separation for COVID cannot be
guaranteed.
"""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import random
import re

SEED = 42
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLITS = ("train", "validation", "test")
CLASSES = ("covid", "normal", "pneumonia")

BASE_DIR = Path(__file__).resolve().parents[2]
CLEANED_DIR = BASE_DIR / "cleaned_dataset"
RESULTS_DIR = BASE_DIR / "results"
SPLITS_DIR = RESULTS_DIR / "splits"

CLEANING_REPORT = RESULTS_DIR / "cleaning_report.csv"
PATIENT_ID_REPORT = RESULTS_DIR / "patient_id_report.csv"
SIMILAR_REPORT = RESULTS_DIR / "similar_images_report.txt"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DSU:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def load_cleaned_images():
    images = {}
    for cls in CLASSES:
        folder = CLEANED_DIR / cls
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                images[(cls, p.name)] = p
    return images


def load_cleaning_sha_map():
    sha_by_raw = {}
    kept_by_sha = {}
    with CLEANING_REPORT.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["Class"].strip()
            raw_name = Path(row["Original Image"].strip()).name
            sha = row["SHA256"].strip()
            sha_by_raw[(cls, raw_name)] = sha
            if row["Status"].strip() == "KEPT":
                kept_name = Path(row["Cleaned Image"].strip()).name
                kept_by_sha[(cls, sha)] = (cls, kept_name)
    return sha_by_raw, kept_by_sha


def resolve_to_cleaned(cls, filename, cleaned_images, sha_by_raw, kept_by_sha):
    key = (cls, filename)
    if key in cleaned_images:
        return key, "DIRECT"
    sha = sha_by_raw.get(key)
    if sha and (cls, sha) in kept_by_sha:
        mapped = kept_by_sha[(cls, sha)]
        if mapped in cleaned_images:
            return mapped, "MAPPED_VIA_SHA256"
    return None, "NOT_IN_CLEANED"


def load_patient_ids():
    key_to_pid = {}
    pid_to_keys = defaultdict(list)
    with PATIENT_ID_REPORT.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["Class"].strip()
            pid = row["Patient ID"].strip()
            for raw_path in row["Image Paths"].split(" | "):
                key = (cls, Path(raw_path.strip()).name)
                key_to_pid[key] = pid
                pid_to_keys[pid].append(key)
    return key_to_pid, pid_to_keys


def parse_similar_pairs():
    text = SIMILAR_REPORT.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(
        r"Distance:\s*(\d+)\s*\r?\n"
        r"Image 1 \(([^)]+)\):\s*(.+?)\s*\r?\n"
        r"Image 2 \(([^)]+)\):\s*(.+?)(?=\r?\n\s*\r?\n|\Z)",
        re.S,
    )
    pairs = []
    for dist_s, c1, p1, c2, p2 in pat.findall(text):
        pairs.append((
            int(dist_s),
            c1.strip(),
            Path(p1.strip()).name,
            c2.strip(),
            Path(p2.strip()).name,
        ))
    return pairs


def assign_groups_to_splits(groups, class_totals, seed):
    rng = random.Random(seed)
    targets = {
        split: {cls: class_totals[cls] * RATIOS[split] for cls in CLASSES}
        for split in SPLITS
    }
    counts = {split: {cls: 0 for cls in CLASSES} for split in SPLITS}
    assignment = {}

    # Order: multi-class groups first, then largest groups first, with seeded tie-breaking.
    annotated = []
    for gid, keys in groups.items():
        cls_counts = Counter(cls for cls, _ in keys)
        is_multi_class = 1 if len(cls_counts) > 1 else 0
        annotated.append((is_multi_class, len(keys), rng.random(), gid, cls_counts))
    annotated.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    for _, _, _, gid, cls_counts in annotated:
        best_split = None
        best_score = None
        for split in SPLITS:
            # Minimize sum of squared normalized errors across affected classes,
            # with overall total balance as a tiny tie-breaker.
            score = 0.0
            for cls, add_n in cls_counts.items():
                target = targets[split][cls]
                after = counts[split][cls] + add_n
                before = counts[split][cls]
                score += ((after - target) / target) ** 2 - ((before - target) / target) ** 2
            total_target = sum(targets[split].values())
            total_after = sum(counts[split].values()) + sum(cls_counts.values())
            total_before = sum(counts[split].values())
            score += 0.05 * (
                ((total_after - total_target) / total_target) ** 2
                - ((total_before - total_target) / total_target) ** 2
            )
            if best_score is None or score < best_score:
                best_score = score
                best_split = split

        assignment[gid] = best_split
        for cls, add_n in cls_counts.items():
            counts[best_split][cls] += add_n

    return assignment, counts, targets


def main():
    cleaned_images = load_cleaned_images()
    sha_by_raw, kept_by_sha = load_cleaning_sha_map()
    key_to_pid, pid_to_keys = load_patient_ids()
    raw_pairs = parse_similar_pairs()

    dsu = DSU()
    for key in cleaned_images:
        dsu.find(key)

    # 1. Group by Patient ID across all classes (prevents shared NIH patient leakage).
    shared_pids = {
        pid: sorted({cls for cls, _ in keys})
        for pid, keys in pid_to_keys.items()
        if len({cls for cls, _ in keys}) > 1
    }
    for pid, keys in pid_to_keys.items():
        valid = [k for k in keys if k in cleaned_images]
        for k in valid[1:]:
            dsu.union(valid[0], k)

    # 2. Group same-class visually similar pairs; flag cross-class pairs for review.
    same_class_edges = Counter()
    same_class_sim_pairs_resolved = []
    skipped_same_class_refs = 0
    cross_class_pairs = []

    for dist, c1, f1, c2, f2 in raw_pairs:
        r1, how1 = resolve_to_cleaned(c1, f1, cleaned_images, sha_by_raw, kept_by_sha)
        r2, how2 = resolve_to_cleaned(c2, f2, cleaned_images, sha_by_raw, kept_by_sha)
        if c1 == c2:
            if r1 is None or r2 is None:
                skipped_same_class_refs += 1
                continue
            if r1 != r2:
                dsu.union(r1, r2)
                same_class_edges[c1] += 1
                same_class_sim_pairs_resolved.append((dist, r1, r2))
        else:
            cross_class_pairs.append((dist, c1, f1, r1, how1, c2, f2, r2, how2))

    # Build final connected-component groups.
    comp_to_keys = defaultdict(list)
    for key in sorted(cleaned_images):
        comp_to_keys[dsu.find(key)].append(key)

    # Assign human-readable, honest Group IDs (never disguised as COVID patient IDs).
    groups = {}
    key_to_gid = {}
    key_to_basis = {}
    sim_cluster_idx = 0
    sim_singleton_idx = 0

    for root_key in sorted(comp_to_keys):
        keys = sorted(comp_to_keys[root_key])
        pids = sorted({key_to_pid[k] for k in keys if k in key_to_pid})
        classes_in_group = {cls for cls, _ in keys}

        if pids:
            if len(pids) == 1 and len(classes_in_group) == 1:
                gid = f"PAT_{pids[0]}"
                basis = "PATIENT_ID"
            elif len(pids) == 1 and len(classes_in_group) > 1:
                gid = f"SHARED_PAT_{pids[0]}"
                basis = "SHARED_PATIENT_ID"
            else:
                gid = f"MERGED_PAT_{pids[0]}_{len(pids)}p"
                basis = "PATIENT_ID+SIMILARITY"
        else:
            if len(keys) > 1:
                sim_cluster_idx += 1
                gid = f"COVID_SIM_{sim_cluster_idx:04d}"
                basis = "SIMILARITY_CLUSTER_NO_PATIENT_ID"
            else:
                sim_singleton_idx += 1
                gid = f"COVID_IMG_{sim_singleton_idx:04d}"
                basis = "SINGLETON_NO_PATIENT_ID"

        groups[gid] = keys
        for k in keys:
            key_to_gid[k] = gid
            key_to_basis[k] = basis

    class_totals = Counter(cls for cls, _ in cleaned_images)
    gid_to_split, split_counts, targets = assign_groups_to_splits(groups, class_totals, SEED)

    # Build per-split rows.
    rows_by_split = {split: [] for split in SPLITS}
    key_to_split = {}
    for key in sorted(cleaned_images):
        cls, fname = key
        gid = key_to_gid[key]
        split = gid_to_split[gid]
        key_to_split[key] = split
        rows_by_split[split].append({
            "Image Path": str(cleaned_images[key]),
            "Filename": fname,
            "Class": cls,
            "Patient ID": key_to_pid.get(key, "UNKNOWN"),
            "Group ID": gid,
            "Grouping Basis": key_to_basis[key],
        })

    # --- VERIFICATION / LEAKAGE CHECKS ---
    all_assigned = [r["Image Path"] for s in SPLITS for r in rows_by_split[s]]
    expected_paths = {str(p) for p in cleaned_images.values()}
    assert len(all_assigned) == len(expected_paths) == 6760, (
        f"Expected 6760 assigned images, got {len(all_assigned)} / {len(expected_paths)}"
    )
    assert len(set(all_assigned)) == len(all_assigned), "Duplicate image assignment detected!"
    assert set(all_assigned) == expected_paths, "Mismatch between assigned images and cleaned_dataset!"

    pid_splits = defaultdict(set)
    gid_splits = defaultdict(set)
    for split in SPLITS:
        for r in rows_by_split[split]:
            gid_splits[r["Group ID"]].add(split)
            if r["Patient ID"] != "UNKNOWN":
                pid_splits[r["Patient ID"]].add(split)

    leaked_pids = [pid for pid, ss in pid_splits.items() if len(ss) > 1]
    leaked_gids = [gid for gid, ss in gid_splits.items() if len(ss) > 1]
    leaked_sim_pairs = [
        (d, r1, r2)
        for d, r1, r2 in same_class_sim_pairs_resolved
        if key_to_split[r1] != key_to_split[r2]
    ]
    shared_pid_splits = {
        pid: sorted(pid_splits[pid]) for pid in sorted(shared_pids)
    }

    assert not leaked_pids, f"Patient ID leakage across splits: {leaked_pids}"
    assert not leaked_gids, f"Group ID leakage across splits: {leaked_gids}"
    assert not leaked_sim_pairs, f"Same-class similarity pair leakage: {len(leaked_sim_pairs)}"

    # --- SAVE OUTPUTS ---
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Image Path", "Filename", "Class", "Patient ID", "Group ID", "Grouping Basis"]
    for split in SPLITS:
        out_csv = SPLITS_DIR / f"{split}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_by_split[split])

    # Flag cross-class similar pairs for manual review.
    cross_csv = SPLITS_DIR / "cross_class_similar_pairs.csv"
    cross_fields = [
        "Distance",
        "Class 1",
        "Original Filename 1",
        "Cleaned Filename 1",
        "Resolution 1",
        "Split 1",
        "Class 2",
        "Original Filename 2",
        "Cleaned Filename 2",
        "Resolution 2",
        "Split 2",
        "Crosses Split",
    ]
    with cross_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cross_fields)
        writer.writeheader()
        for dist, c1, f1, r1, how1, c2, f2, r2, how2 in cross_class_pairs:
            s1 = key_to_split[r1] if r1 else "NOT_IN_CLEANED"
            s2 = key_to_split[r2] if r2 else "NOT_IN_CLEANED"
            crosses = "YES" if (r1 and r2 and s1 != s2) else ("N/A" if not (r1 and r2) else "NO")
            writer.writerow({
                "Distance": dist,
                "Class 1": c1,
                "Original Filename 1": f1,
                "Cleaned Filename 1": r1[1] if r1 else "NOT_IN_CLEANED",
                "Resolution 1": how1,
                "Split 1": s1,
                "Class 2": c2,
                "Original Filename 2": f2,
                "Cleaned Filename 2": r2[1] if r2 else "NOT_IN_CLEANED",
                "Resolution 2": how2,
                "Split 2": s2,
                "Crosses Split": crosses,
            })

    # Write summary report.
    cross_crossing_count = sum(
        1 for _, _, _, r1, _, _, _, r2, _ in cross_class_pairs
        if r1 and r2 and key_to_split[r1] != key_to_split[r2]
    )
    cross_same_split = sum(
        1 for _, _, _, r1, _, _, _, r2, _ in cross_class_pairs
        if r1 and r2 and key_to_split[r1] == key_to_split[r2]
    )
    cross_unresolved = sum(
        1 for _, _, _, r1, _, _, _, r2, _ in cross_class_pairs
        if not (r1 and r2)
    )

    lines = [
        "TRAIN / VALIDATION / TEST SPLIT SUMMARY",
        "========================================",
        f"Seed: {SEED}",
        f"Target ratio: 70:15:15 (train/validation/test)",
        f"Total cleaned images: {len(cleaned_images)}",
        f"Total groups: {len(groups)}",
        f"  COVID similarity multi-image clusters: {sim_cluster_idx}",
        f"  COVID singleton images (no patient ID): {sim_singleton_idx}",
        "",
        "SPLIT COUNTS & CLASS DISTRIBUTIONS",
        "----------------------------------",
    ]
    for split in SPLITS:
        tot = sum(split_counts[split].values())
        pct = 100.0 * tot / len(cleaned_images)
        lines.append(
            f"{split.upper():10s}: {tot:4d} ({pct:5.2f}%) | "
            + " | ".join(
                f"{cls}={split_counts[split][cls]} ({100.0 * split_counts[split][cls] / class_totals[cls]:.2f}%)"
                for cls in CLASSES
            )
        )

    lines += [
        "",
        "SHARED NIH PATIENT IDS ACROSS CLASSES (NORMAL & PNEUMONIA)",
        "----------------------------------------------------------",
        f"Count: {len(shared_pids)}",
    ]
    for pid, cs in sorted(shared_pids.items()):
        lines.append(f"  {pid}: classes={cs}, assigned_split={shared_pid_splits[pid]}")

    lines += [
        "",
        "SAME-CLASS SIMILARITY GROUPING (FROM similar_images_report.txt)",
        "---------------------------------------------------------------",
        f"Total pairs parsed from report: {len(raw_pairs)}",
        f"Resolved distinct same-class edges applied: {dict(sorted(same_class_edges.items()))}",
        f"Same-class raw pairs skipped (image not in cleaned_dataset, e.g. .jfif): {skipped_same_class_refs}",
        "",
        "CROSS-CLASS SIMILAR PAIRS FLAGGED FOR MANUAL REVIEW",
        "---------------------------------------------------",
        f"Total cross-class pairs in report: {len(cross_class_pairs)}",
        f"  In same split: {cross_same_split}",
        f"  Across different splits: {cross_crossing_count}",
        f"  Unresolved (not in cleaned_dataset): {cross_unresolved}",
        f"  Saved to: {cross_csv}",
        "",
        "LEAKAGE & COMPLETENESS VERIFICATION",
        "-----------------------------------",
        f"Images assigned: {len(all_assigned)} / {len(expected_paths)} (exact match, no duplicates: PASS)",
        f"Patient IDs crossing splits: {len(leaked_pids)} (PASS)",
        f"Group IDs crossing splits: {len(leaked_gids)} (PASS)",
        f"Resolved same-class similarity pairs crossing splits: {len(leaked_sim_pairs)} (PASS)",
        "",
        "LIMITATIONS",
        "-----------",
        "1. COVID patient IDs are unavailable (no source metadata exists). Patient IDs were",
        "   NOT invented; COVID images are grouped only by perceptual similarity from",
        "   similar_images_report.txt (threshold 5). COVID patient-level separation cannot",
        "   be guaranteed.",
        "2. NORMAL/PNEUMONIA OTHER_IM- and OTHER_NORMAL2-IM- IDs are derived from filename",
        "   conventions without an external manifest.",
        f"3. Cross-class visually similar pairs ({len(cross_class_pairs)} pairs) were NOT auto-merged across",
        "   labels and are flagged in cross_class_similar_pairs.csv for manual review.",
    ]

    summary_path = SPLITS_DIR / "split_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nSaved: {SPLITS_DIR}")


if __name__ == "__main__":
    main()
