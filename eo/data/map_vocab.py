# eo/data/map_vocab.py
"""A2's map vocabulary: RGB-map tokens appended after a base's last id (A2 Step 3.1, `.venv`).

    [0, B)                 the base, untouched. B is the checkpoint's vocab size: 81,296 for A2's base (the
                           nc temporal layout, eo/data/temporal_vocab_nc.py; plan decision 12)
    B + c                  the ALIGNED slot, c in 0..63,999   (b224_64000_long: 196 tokens, 14 x 14)
    B + 64,000 + c         the SHORT slot,   c in 0..15,359   (b256_15360_long: 256 tokens, 16 x 16)
    B + 79,360 + c         the LONG slot,    c in 0..999      (c1000_256L: 1,024 tokens, 32 x 32)
    B + 80,360             EO_MAP, shared by every task and arm
    B + 80,361 + t         BO_MAP_<task>, t in LULC, PASTIS, CLOUDSEN12, KUROSIWO, BURNSCARS, SPARE1..3
                           TOTAL = B + 80,369 (161,665 on A2's base)

WHY ONE SLOT PER ARM. Step 4.0 picks one of three frozen map tokenizers (eo/maps/frozen.ARMS) by an R0
fine-tune of each. Giving each arm its own slot in one layout lets the three fine-tunes start from ONE
extended base with one identity check, and keeps any arm's ids where they are after the pick. A slot's codes
mean that arm's codes only; the other two slots' rows stay untrained in that arm's runs and decoding is
constrained to the arm's slot (eo/eval/seg.py).

WHY PER-TASK BO AND ONE EO. `BO_MAP_<task>` is the task token (plan decision 8, "Task tokens"): it tells the
model which palette assignment to write. The block ends the same way for every task.

THE MODALITY. Map codes take modality id MAP_MODALITY_ID (10: the base's ids are the image modalities 1..6,
BEN 8 and Date 9), so per-modality logging gains `loss_MAP`. BO_MAP and EO_MAP get 0, like every BO/EO.

DERIVED FROM THE BASE. `for_base(vocab_size)` builds the layout over any temporal base the repo knows
(temporal_vocab_nc.for_vocab_size: 81,296 nc, 87,664 v1). The module-level names are the layout over A2's base
(nc, 81,296), and are what lm_dataset/modality_registry resolves for dataset `geobench_seg`.

⚠ A ONE-WAY DOOR once anything trains on map ids (R0's first fine-tune or R1's mid-training). Rows are
appended, never inserted: every base id maps to itself (gate Z4, and the extension's identity check).

THE COMPACT LAYOUT (`map_c`, 2026-12-06; Paper C Thread 1, Enric's decision 10 of 2026-12-03). One arm,
COMPACT_ARM = b4375_224 (the universal map tokenizer), over the nc temporal base only:
    [0, 81,296)            the base, untouched
    81,296 + c             b4375_224's code c, c in 0..4,374: THE SAME IDS as in the full layout
    85,671                 EO_MAP
    85,672 + t             BO_MAP_<task>, TASKS order       TOTAL_VOCAB_SIZE_C = 85,680
Every compact id means what one full-layout id means (`full_ids`), so a compact table is a row selection of a full
one: extend_checkpoint.py --layout map_c draws A2's 80,369 rows and keeps these (gate T2, verify_thread1.py), and a
model trained at 161,665 compacts by the same selection. The SIZE tells the two apart: `for_total(85,680)` is map_c
and `for_total(161,665)` the full layout; the module-level names below stay the full layout's, map_c's are LAYOUT_C
and TOTAL_VOCAB_SIZE_C (registry surface: eo/data/map_vocab_c.py). map_c's `slot` refuses every other arm and alias,
and its `record()` names it. A second one-way door, guarded by T1, T2 and T10.

TASK TAGS (`TASK_TAGS`, 2026-12-11; Paper C's consistency thread, Step 4): new names for existing task rows. A new
task writes behind a row that no task trained beside it uses, and no id moves. `bo` resolves a tagged name to its
row in every layout; `record()` does not name tags, so every extension.json keeps the layout it was written for.

Runs in `.venv` and `a2seg`: stdlib, the contract-free vocab modules. Import does no file I/O.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType
from typing import Dict, List, Sequence, Tuple

from eo.data import temporal_vocab_nc as _tvnc
from eo.data.eo_vocab import ModalityInfo

#: Step 4.0's arms, in slot order: (codes, tokens per map, grid side). eo/maps/frozen.ARMS names their files.
ARMS: Dict[str, Tuple[int, int, int]] = {"aligned": (64_000, 196, 14), "short": (15_360, 256, 16),
                                         "long": (1_000, 1_024, 32)}
#: Step 4.0's follow-up tokenizers (Enric, 2026-11-20, evening; plan Step 4.0 "follow-ups"): ALIASES of the slots
#: above, never new ids. name -> (slot arm, codes, tokens per map, grid side). A follow-up's codes c take the slot's
#: ids off + c for c < codes: in the map base every slot row is untrained (mean + noise), so any run that starts
#: from it may use any untrained ids, and the layout (and its record in extension.json, gate Z4) stays as built.
#: ⚠ Two arms that alias one slot must never train in one model.
#: cosmos16_224: Step 4.0's follow-up 2 (Enric, 2026-11-22), Cosmos Tokenize1-DI16x16 fine-tuned on renders
#: (frozen D:d224_cosmos16_lg), the aligned arm's geometry and codebook size.
#: cells_<task>: A2 Step 4.2's Route B (plan Step 4.2, item 2), ONE CLASS TOKEN PER CELL of a 28 x 28 grid at 8 px on the
#: 224 canvas, no tokenizer: code c is the task's label c (PASTIS 0-18 and VOID 19; CloudSen12's 4 classes), the cells
#: computed by eo/maps/cells.py. Each task takes its own slot, so the two tasks' ids never coincide.
ALIASES: Dict[str, Tuple[str, int, int, int]] = {"b256_64000": ("aligned", 64_000, 256, 16),
                                                 "c4375_224": ("short", 4_375, 784, 28),
                                                 "c1000_224a": ("long", 1_000, 784, 28),
                                                 "cosmos16_224": ("aligned", 64_000, 196, 14),
                                                 "cells_pastis": ("long", 20, 784, 28),
                                                 "cells_cloudsen12": ("short", 4, 784, 28),
                                                 #: A2 Step 4.3's palette ablation: the aligned tokenizer and slot, the
                                                 #: maps rendered with palette.ARBITRARY (palette.arm_palette)
                                                 "aligned_arb": ("aligned", 64_000, 196, 14),
                                                 #: A2 Step 7.0j's diagnostic arm (eo/maps/frozen.DIAG): b224_4375_long,
                                                 #: 196 tokens on the inputs' 14 x 14 grid with 4,375 codes, in the
                                                 #: aligned slot's first 4,375 ids (never trained beside aligned)
                                                 "b4375_224": ("aligned", 4_375, 196, 14)}
#: The universal map tokenizer plan's diagnostic arm (docs/plans/a2_universal_map_tokenizer.md, U2, 2026-11-28):
#: b224_15360_long, 196 tokens with 15,360 codes, in the short slot's 15,360 ids (never trained beside short or c4375_224)
ALIASES["b15360_224"] = ("short", 15_360, 196, 14)
#: The plan's held-out arm (G1, 2026-11-29): b224_4375_lo12, b224_4375_long's recipe without CloudSen12's maps, in the
#: aligned slot's first 4,375 ids, exactly b4375_224's (never trained beside b4375_224 or aligned)
ALIASES["b4375l12_224"] = ("aligned", 4_375, 196, 14)
#: Route B's aliases, by task (eo/maps/cells.py and eo/eval/seg_routes.py read them).
CELL_ARMS: Dict[str, str] = {"pastis": "cells_pastis", "cloudsen12": "cells_cloudsen12"}


def spec(arm: str) -> Tuple[int, int, int]:
    """(codes, tokens per map, grid side) of a Step 4.0 arm or a follow-up alias."""
    if arm in ARMS:
        return ARMS[arm]
    if arm in ALIASES:
        return ALIASES[arm][1:]
    raise KeyError(f"unknown map arm {arm!r}: {sorted(ARMS) + sorted(ALIASES)}")


#: The task tokens, in id order. Three spares, so a task added later does not move EO_MAP or a slot.
TASKS: Tuple[str, ...] = ("LULC", "PASTIS", "CLOUDSEN12", "KUROSIWO", "BURNSCARS", "SPARE1", "SPARE2", "SPARE3")
#: eo/maps' dataset names -> the task token.
DATASET_TASK = {"lulc": "LULC", "pastis": "PASTIS", "cloudsen12": "CLOUDSEN12", "kurosiwo": "KUROSIWO",
                "burnscars": "BURNSCARS"}
#: Tagged names (TASK TAGS in the module docstring). "mm5b": MM-5B's three hierarchy levels (Paper C's consistency
#: thread, Step 4, decided 2026-12-11) write behind three rows no M arm trains, so no id moves. ⚠ A row then has two
#: names, so a run must never train two names on one row (`check_distinct_rows`): a run that trains the tag trains
#: neither A2's LULC map task nor Burn Scars, which would need a row of its own.
TASK_TAGS: Dict[str, Dict[str, str]] = {"mm5b": {"mm5b_l1": "SPARE1", "mm5b_l2": "LULC", "mm5b_l3": "BURNSCARS"}}
#: Rows a tag never takes: flagship 1's two spares (BO_MAP_ICL, <SEP>) and the M arms' three map tasks.
TAG_RESERVED: Tuple[str, ...] = ("SPARE2", "SPARE3", "PASTIS", "CLOUDSEN12", "KUROSIWO")
#: Every tagged name -> its row.
TAGGED_TASK: Dict[str, str] = {n: r for _tag in TASK_TAGS.values() for n, r in _tag.items()}


def tag_problems(tags: Dict[str, Dict[str, str]]) -> List[str]:
    """Everything wrong with a set of tags. Empty = valid. verify_mm5b_tokens.py (K5) feeds it broken ones."""
    out = []
    names = [n for tag in tags.values() for n in tag]
    if len(set(names)) != len(names):
        out.append("a tagged name appears twice")
    for t, tag in tags.items():
        for n, r in tag.items():
            if n in DATASET_TASK or n in TASKS:
                out.append(f"tag {t}: {n!r} shadows a dataset or row name")
            if r not in TASKS:
                out.append(f"tag {t}: {n!r} names {r!r}, which is not a task row")
            elif r in TAG_RESERVED:
                out.append(f"tag {t}: {n!r} takes {r}, which is reserved")
        if len(set(tag.values())) != len(tag):
            out.append(f"tag {t}: two names on one row")
    return out


def check_distinct_rows(tasks: Sequence[str]) -> Dict[str, str]:
    """Each map task name a run trains -> the row it writes behind. Refuses an unknown name, and two names on one
    row (a tagged name beside its row's own task, e.g. lulc beside mm5b_l2)."""
    rows: Dict[str, str] = {}
    for t in tasks:
        r = DATASET_TASK.get(t) or TAGGED_TASK.get(t) or (t if t in TASKS else None)
        if r is None:
            raise KeyError(f"unknown map task {t!r}")
        rows[t] = r
    by_row: Dict[str, List[str]] = {}
    for t, r in rows.items():
        by_row.setdefault(r, []).append(t)
    shared = {r: ts for r, ts in by_row.items() if len(ts) > 1}
    if shared:
        raise ValueError(f"two task names on one row: {shared}")
    return rows


MAP_MODALITY_ID = 10
MAP = "MAP"
N_CODES = sum(c for c, _, _ in ARMS.values())        # 80,360
N_NEW = N_CODES + 1 + len(TASKS)                     # 80,369
#: The two layouts (THE COMPACT LAYOUT in the module docstring): FULL is the one above (161,665 ids on A2's base);
#: COMPACT ("map_c", Paper C Thread 1's decision 10) holds COMPACT_ARM alone, 85,680 ids over the nc temporal base.
FULL, COMPACT = "map", "map_c"
COMPACT_ARM = "b4375_224"
N_NEW_C = ALIASES[COMPACT_ARM][1] + 1 + len(TASKS)   # 4,384


@dataclass(frozen=True)
class MapLayout:
    """The map ids over one base. `base` is the base's registry module (a temporal layout)."""
    base_vocab: int
    base: ModuleType = field(compare=False, repr=False)
    slots: Dict[str, Tuple[int, int]] = field(compare=False)      # arm -> (offset, size)
    eo_map: int = 0
    bo_map: Dict[str, int] = field(default_factory=dict, compare=False)
    total: int = 0
    name: str = FULL                                              # FULL (161,665 on A2's base) or COMPACT (85,680)

    @property
    def pad_id(self) -> int:
        return int(self.base.PAD_ID)

    @property
    def n_new(self) -> int:
        return self.total - self.base_vocab

    def slot(self, arm: str) -> Tuple[int, int]:
        """(first id, codes) of an arm's slot; an alias takes the first `codes` ids of its parent slot. The compact
        layout holds COMPACT_ARM alone and refuses every other arm and alias."""
        if self.name == COMPACT:
            if arm not in self.slots:
                raise KeyError(f"layout {COMPACT} ({self.total} ids) holds arm {COMPACT_ARM} only, not {arm!r}")
            return self.slots[arm]
        if arm in ALIASES:
            parent, codes = ALIASES[arm][0], ALIASES[arm][1]
            off, size = self.slot(parent)
            if codes > size:
                raise ValueError(f"alias {arm}: {codes} codes do not fit slot {parent}'s {size}")
            return off, codes
        if arm not in self.slots:
            raise KeyError(f"unknown map arm {arm!r}: {sorted(self.slots) + sorted(ALIASES)}")
        return self.slots[arm]

    def bo(self, task: str) -> int:
        t = DATASET_TASK.get(task, TAGGED_TASK.get(task, task))
        if t not in self.bo_map:
            raise KeyError(f"unknown map task {task!r}: {list(self.bo_map)}")
        return self.bo_map[t]

    def map_block(self, arm: str, task: str, codes: Sequence[int]) -> List[int]:
        """Raw codes (0..size-1) -> [BO_MAP_<task>, ids..., EO_MAP]. Casts each code to int first: the token
        arrays are uint16, and an offset past 65,535 would wrap silently."""
        off, size = self.slot(arm)
        n_tok = spec(arm)[1]
        cs = [int(c) for c in codes]
        if len(cs) != n_tok:
            raise ValueError(f"arm {arm} writes {n_tok} tokens a map, got {len(cs)}")
        if min(cs) < 0 or max(cs) >= size:
            raise ValueError(f"a code outside arm {arm}'s 0..{size - 1}: {min(cs)}..{max(cs)}")
        return [self.bo(task)] + [off + c for c in cs] + [self.eo_map]

    def decode_block(self, arm: str, ids: Sequence[int]) -> List[int]:
        """map_block's body -> raw codes. Refuses an id outside the arm's slot."""
        off, size = self.slot(arm)
        out = []
        for t in ids:
            c = int(t) - off
            if not 0 <= c < size:
                raise ValueError(f"id {int(t)} is outside arm {arm}'s slot [{off}, {off + size})")
            out.append(c)
        return out

    def record(self) -> Dict:
        """What extension.json keeps under `map_vocab`, so a base names the layout it was written for. The full
        layout's record is exactly what it was before the compact one existed (A2's extension.json files hold it,
        and verify_init compares them); the compact one's names itself and the full layout's rows it selects."""
        rec = {"base_vocab": self.base_vocab, "base_layout": getattr(self.base, "NAME", "v1"),
               "slots": {a: list(v) for a, v in self.slots.items()}, "eo_map": self.eo_map,
               "bo_map": dict(self.bo_map), "total": self.total, "pad_id": self.pad_id,
               "modality_id": MAP_MODALITY_ID, "arms": {a: list(v) for a, v in ARMS.items()}}
        if self.name == COMPACT:
            rec = {"name": COMPACT, **rec, "arms": {COMPACT_ARM: list(spec(COMPACT_ARM))},
                   "selects": {"from_total": self.full().total, "ranges": _ranges(self.full_ids())}}
        return rec

    def full(self) -> "MapLayout":
        """The full layout over this layout's base."""
        return build(self.base_vocab, self.base)

    def full_ids(self) -> List[int]:
        """For each id of this layout, in order, the id with the same meaning in the full layout over the same base:
        the identity for the full layout; for the compact one, the base's ids, COMPACT_ARM's codes (the same ids),
        EO_MAP and each BO_MAP_<task>. So a compact table is this row selection of a full one."""
        full = self.full()
        if self.name == FULL:
            return list(range(self.total))
        off, n = self.slots[COMPACT_ARM]
        if full.slot(COMPACT_ARM) != (off, n):
            raise ValueError(f"{COMPACT_ARM}'s codes sit at {(off, n)} here and {full.slot(COMPACT_ARM)} in the full layout")
        out = list(range(self.base_vocab)) + list(range(off, off + n)) + [full.eo_map]
        out += [full.bo_map[t] for t in sorted(self.bo_map, key=self.bo_map.get)]
        if len(out) != self.total:
            raise ValueError(f"the selection has {len(out)} rows for a {self.total}-id layout")
        return out


def build(base_vocab: int, base: ModuleType) -> MapLayout:
    off, slots = int(base_vocab), {}
    for arm, (codes, _, _) in ARMS.items():
        slots[arm] = (off, codes)
        off += codes
    eo_map = off
    bo_map = {t: eo_map + 1 + i for i, t in enumerate(TASKS)}
    return MapLayout(base_vocab=int(base_vocab), base=base, slots=slots, eo_map=eo_map, bo_map=bo_map,
                     total=eo_map + 1 + len(TASKS))


def build_c(base_vocab: int, base: ModuleType) -> MapLayout:
    """The compact layout (map_c): COMPACT_ARM's codes at the ids the full layout gives them (the first ids after the
    base), then EO_MAP and BO_MAP_<task> in TASKS order. Over the nc temporal base only."""
    if getattr(base, "NAME", None) != "nc" or int(base_vocab) != int(base.TOTAL_VOCAB_SIZE):
        raise ValueError(f"layout {COMPACT} exists over the nc temporal base ({_tvnc.TOTAL_VOCAB_SIZE} ids) only, not "
                         f"over a {base_vocab}-id {getattr(base, 'NAME', 'v1')} base")
    off, codes = build(base_vocab, base).slot(COMPACT_ARM)
    eo_map = off + codes
    bo_map = {t: eo_map + 1 + i for i, t in enumerate(TASKS)}
    return MapLayout(base_vocab=int(base_vocab), base=base, slots={COMPACT_ARM: (off, codes)}, eo_map=eo_map,
                     bo_map=bo_map, total=eo_map + 1 + len(TASKS), name=COMPACT)


def for_base(vocab_size: int, layout: str = FULL) -> MapLayout:
    """The map layout over a temporal base of this size (81,296 nc or 87,664 v1). Refuses any other size. `layout`
    COMPACT is map_c, over the nc base only."""
    if layout not in (FULL, COMPACT):
        raise ValueError(f"map layout {layout!r}: {FULL} or {COMPACT}")
    make = build if layout == FULL else build_c
    return make(int(vocab_size), _tvnc.for_vocab_size(int(vocab_size)))


def for_total(total: int) -> MapLayout:
    """The map layout whose TOTAL is this (a fine-tuned checkpoint's vocab size). The size tells the two apart: 85,680
    is the compact layout, and any other total the full layout over the base it leaves (161,665 over nc, 168,033 over
    v1; a size that leaves no known base is refused)."""
    if int(total) == _tvnc.TOTAL_VOCAB_SIZE + N_NEW_C:
        return for_base(_tvnc.TOTAL_VOCAB_SIZE, COMPACT)
    return for_base(int(total) - N_NEW)


def _ranges(ids: Sequence[int]) -> List[List[int]]:
    """Consecutive runs of ids as [first, stop) pairs."""
    out: List[List[int]] = []
    for i in ids:
        if out and out[-1][1] == int(i):
            out[-1][1] += 1
        else:
            out.append([int(i), int(i) + 1])
    return out


def layout_problems(lay: MapLayout) -> List[str]:
    """Everything wrong with a proposed map layout. Empty = valid. Gate Z4 feeds it broken ones."""
    out = []
    new = []
    for arm, (o, s) in lay.slots.items():
        new += list(range(o, o + s))
    new += [lay.eo_map] + list(lay.bo_map.values())
    if len(set(new)) != len(new):
        out.append("map ids are not distinct")
    clash = [i for i in (min(new), ) if i < lay.base_vocab]
    if clash:
        out.append(f"map ids start at {min(new)}, inside the base's {lay.base_vocab} ids")
    if sorted(new) != list(range(lay.base_vocab, lay.base_vocab + len(new))) or lay.total != lay.base_vocab + len(new):
        out.append("map ids are not the contiguous block right after the base's last id")
    if lay.pad_id >= lay.base_vocab:
        out.append(f"PAD {lay.pad_id} is not a base id")
    if lay.name not in (FULL, COMPACT):
        out.append(f"layout name {lay.name!r} is neither {FULL} nor {COMPACT}")
    elif lay.name == COMPACT:
        if list(lay.slots) != [COMPACT_ARM] or lay.slots[COMPACT_ARM][1] != spec(COMPACT_ARM)[0]:
            out.append(f"the compact layout's one slot is not {COMPACT_ARM}'s {spec(COMPACT_ARM)[0]} codes")
        elif lay.slots[COMPACT_ARM] != lay.full().slot(COMPACT_ARM):
            out.append(f"{COMPACT_ARM}'s codes are not at the ids the full layout gives them")
    elif [s for _, s in lay.slots.values()] != [c for c, _, _ in ARMS.values()]:
        out.append("a slot's size is not its arm's codebook")
    return out


# --- A2's base: the module-level registry surface (dataset `geobench_seg`) -----------------------------
LAYOUT = for_base(_tvnc.TOTAL_VOCAB_SIZE)
BASE_VOCAB = LAYOUT.base_vocab                        # 81,296
TOTAL_VOCAB_SIZE = LAYOUT.total                       # 161,665
PAD_ID = LAYOUT.pad_id                                # 81,187, unchanged
EO_MAP = LAYOUT.eo_map
BO_MAP = dict(LAYOUT.bo_map)
SLOTS = dict(LAYOUT.slots)

MODALITIES: Dict[str, ModalityInfo] = dict(_tvnc.MODALITIES)
for _arm, (_o, _s) in SLOTS.items():
    MODALITIES[f"{MAP}_{_arm}"] = ModalityInfo(name=f"{MAP}_{_arm}", codebook_size=_s, data_type="map",
                                               tokens_per_sample=ARMS[_arm][1], codebook_offset=_o,
                                               bo_id=BO_MAP["PASTIS"], eo_id=EO_MAP)
MODALITY_TO_ID: Dict[str, int] = dict(_tvnc.MODALITY_TO_ID)
MODALITY_TO_ID[MAP] = MAP_MODALITY_ID
ID_TO_MODALITY: Dict[int, str] = {i: n for n, i in MODALITY_TO_ID.items()}

assert N_NEW == 80_369 and TOTAL_VOCAB_SIZE == 161_665, "64,000 + 15,360 + 1,000 codes + EO_MAP + 8 task tokens"
assert not layout_problems(LAYOUT), layout_problems(LAYOUT)
assert MAP_MODALITY_ID not in _tvnc.ID_TO_MODALITY, "the map's modality id is taken"
assert all(MODALITY_TO_ID[n] == i for n, i in _tvnc.MODALITY_TO_ID.items()), "a base modality id moved"
assert for_base(87_664).total == 87_664 + N_NEW, "the v1 temporal base (T360-T) takes the same layout"
assert not set(ALIASES) & set(ARMS), "a follow-up alias shadows a Step 4.0 arm"
assert all(LAYOUT.slot(_a) == (LAYOUT.slots[ALIASES[_a][0]][0], ALIASES[_a][1]) for _a in ALIASES), "an alias does not fit its slot"
del _arm, _o, _s

# --- Paper C's compact layout (map_c) over the same base. Its registry surface is eo/data/map_vocab_c.py, which
# lm_dataset/modality_registry resolves for dataset `geobench_seg` when the model has TOTAL_VOCAB_SIZE_C ids.
LAYOUT_C = for_base(_tvnc.TOTAL_VOCAB_SIZE, COMPACT)
TOTAL_VOCAB_SIZE_C = LAYOUT_C.total                   # 85,680
assert N_NEW_C == 4_384 and TOTAL_VOCAB_SIZE_C == 85_680, "4,375 codes + EO_MAP + 8 task tokens"
assert not layout_problems(LAYOUT_C), layout_problems(LAYOUT_C)
assert LAYOUT_C.slot(COMPACT_ARM) == LAYOUT.slot(COMPACT_ARM), "map_c moved b4375_224's codes"
assert for_total(TOTAL_VOCAB_SIZE_C) == LAYOUT_C and for_total(TOTAL_VOCAB_SIZE) == LAYOUT, "for_total tells them apart"
assert LAYOUT_C.full_ids()[LAYOUT_C.eo_map:] == [LAYOUT.eo_map] + [LAYOUT.bo_map[t] for t in TASKS], "map_c's EO/BO_MAP"
# --- The task tags (TASK TAGS in the module docstring)
assert not tag_problems(TASK_TAGS), tag_problems(TASK_TAGS)
assert all(_l.bo(_n) == _l.bo_map[_r] for _l in (LAYOUT, LAYOUT_C) for _n, _r in TAGGED_TASK.items()), \
    "a tagged name does not resolve to its row"


def get_modality(name: str) -> ModalityInfo:
    if name.startswith(MAP + "_"):
        return MODALITIES[name]
    return _tvnc.get_modality(name)
