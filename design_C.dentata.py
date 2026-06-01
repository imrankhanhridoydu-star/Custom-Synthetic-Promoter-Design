#!/usr/bin/env python3
"""
design.py -- Synthetic Promoter Designer for Chestnut (Castanea spp.)
======================================================================
Target: Dual heat + wound inducible promoter for chestnut trees
Background: Win3.12T (wound-responsive, Castanea)
Approach: Literature-grounded promoter architecture learning from
          8 natural promoters (3 heat, 5 wound) + motif grammar assembly

Scientific basis:
  - Gurr & Rushton (2005) Plant Biotechnol J: synthetic promoter design
    via modular cis-element assembly
  - Reddy et al. (2002) Funct Plant Biol: motif positional preferences
  - Liu et al. (2008) Plant Physiol: stacking HSE + WRE elements
  - Yang et al. (2010) Plant Cell Rep: synthetic promoters via GP2Pro/GPro framework
  - Koschmann et al. (2012) PLOS Genet: promoter architecture models
  - Yamaguchi-Shinozaki & Shinozaki (2006): DREB/CRT elements

Usage:
    python design.py \
        --fasta  promoter_best_available_sequences_NOT_TSS_VERIFIED.fasta \
        --plantcare  PlantCARE_all_motif_hits_compiled_like_PLACE_1_.csv \
        --plantpan   PlantPAN4_all_motif_hits_compiled.csv \
        --place      actual_PLACE_all_motif_hits.csv \
        [--output_prefix synthetic_promoter] \
        [--n_candidates 5] \
        [--target_length 1000] \
        [--seed 42] \
        [--min_activity_log2fold 4.0]
"""

import argparse
import re
import sys
import json
import random
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def truthy(value) -> bool:
    """Return True for common yes/true/1 flags from CSV files."""
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"yes", "y", "true", "t", "1"}


def normalise_identifier(value: str) -> str:
    """Normalise promoter IDs so CSV IDs and FASTA names can be matched more reliably."""
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def clean_dna(seq: str) -> str:
    """Keep only unambiguous DNA bases from a sequence string."""
    return re.sub(r"[^ACGT]", "", str(seq).upper())


# ------------------------------------------------------------------------------
#  CONSTANTS / RESEARCH-DERIVED RULES
# ------------------------------------------------------------------------------

# Canonical HSE (Heat Shock Element) consensus  nGAAn repeats (Pelham 1982)
# Activated by HSF (Heat Shock Factor) trimers
HSE_CONSENSUS    = "GAANNTTC"          # perfect HSE unit
HSE_VARIANTS     = ["AGAANNTTCT", "TTCTAGAA", "AGAAC", "TTCTA", "NTTCNNNGAAN"]
HSE_CANONICAL    = "GAATCTTC"          # most active in plants (Nover 1987)

# Wound-Responsive Elements (WRE)
WBOX_CONSENSUS   = "TTGAC"             # W-box core; WRKY TF binding (Eulgem 2000)
WBOX_VARIANTS    = ["TGACC", "TGACT", "TTGACT", "TTGACC", "TTTGACT", "TTTGACC"]
GCC_BOX          = "AGCCGCC"           # ERF/DREB binding; pathogen + wound
JARE_MOTIF       = "TGACG"            # JA-responsive (jasmonate)
PIN2_BOX         = "AACGTG"           # Tomato Pin2 T/G-box (jasmonate wound)
WUN_MOTIF        = "AAATTTCAAA"       # WUN-motif (wound up)

# Core promoter architecture (-35 to -1 relative to TSS)
TATA_BOX         = "TATAAAT"          # canonical TATA
TATA_VARIANTS    = ["TATAAAAT", "TATAAA", "TATATA", "TATATAT"]
CAAT_BOX         = "CCAAT"            # upstream CAAT at -70 to -60
CCAAT_HSP        = "CCAAT"            # heat-shock specific CAAT (Bienz 1986)

# Abiotic stress bridge elements
DRECRT           = "GCCGAC"           # DRE/CRT core (Yamaguchi-Shinozaki 2006)
ARE_ELEMENT      = "TGGTTT"           # Anaerobic response element (also stress)
LTR_ELEMENT      = "CCGAAA"          # Low temperature / abiotic stress
MYC_BOX          = "CACATG"          # MYC bHLH binding (JA signaling)
MYB_BOX          = "TAACGG"          # MYB binding (drought+wound)

# Promoter zone definitions (distance from TSS, negative = upstream)
ZONES = {
    "distal_enhancer"    : (-1000, -500),   # distal regulatory region
    "proximal_enhancer"  : (-500,  -200),   # proximal enhancer
    "core_proximal"      : (-200,  -80),    # stress element cluster zone
    "core_promoter"      : (-80,   -1),     # TATA + CAAT zone
}

# Motif category -> response type mapping
CATEGORY_RESPONSE = {
    "heat"            : "heat",
    "wound_defense"   : "wound",
    "jasmonate"       : "wound",    # JA is primary wound signal
    "jasmonate_meja"  : "wound",
    "ethylene"        : "wound",    # ET cooperates with JA in wound
    "ethylene_ERF"    : "wound",
    "abiotic_stress"  : "both",
    "core_promoter"   : "core",
    "core_or_architecture": "core",
    "tf_binding"      : "auxiliary",
    "aba"             : "stress",
    "myb"             : "auxiliary",
    "myc_bhlh"        : "wound",
    "other"           : "other",
}

# ------------------------------------------------------------------------------
#  DATA CLASSES
# ------------------------------------------------------------------------------

@dataclass
class PromoterRecord:
    """Parsed FASTA promoter with metadata extracted from header."""
    name         : str
    response_type: str          # "heat", "wound", "both"
    sequence     : str
    fold         : Optional[float]
    log2fold     : Optional[float]
    seq_type     : str          # "proximal_fragment", "full_length", etc.
    is_background: bool = False

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def gc_content(self) -> float:
        g = self.sequence.upper().count("G")
        c = self.sequence.upper().count("C")
        return (g + c) / max(len(self.sequence), 1)

    @property
    def activity_weight(self) -> float:
        """Weight for model training based on activity data."""
        if self.log2fold and self.log2fold > 0:
            return self.log2fold / 12.0   # normalise to ~0-1
        if self.fold and self.fold > 0:
            return math.log2(self.fold) / 12.0
        return 0.5  # unknown -> neutral weight


@dataclass
class CisElement:
    """A single cis-regulatory element extracted from databases."""
    name         : str
    sequence     : str
    category     : str
    response     : str           # heat / wound / both / core / auxiliary
    position     : int           # position in parent promoter
    strand       : str
    promoter_id  : str
    source       : str           # PlantCARE / PLACE / PlantPAN4
    description  : str = ""
    score        : float = 1.0   # relevance score

    @property
    def length(self) -> int:
        return len(self.sequence.strip())


@dataclass
class PromoterArchitecture:
    """
    Learned promoter architecture model.
    Captures positional preferences and co-occurrence of cis-elements.
    """
    # Zone-level motif frequency tables
    zone_freq     : dict = field(default_factory=dict)
    # Positional distribution of each response type
    pos_dist      : dict = field(default_factory=dict)
    # Core motif consensus sequences
    heat_elements : list = field(default_factory=list)
    wound_elements: list = field(default_factory=list)
    core_elements : list = field(default_factory=list)
    # GC% statistics
    gc_mean       : float = 0.40
    gc_std        : float = 0.05
    # Average promoter length
    avg_length    : float = 800.0
    # Co-occurrence matrix (motif_name -> set of co-occurring names)
    cooccurrence  : dict = field(default_factory=dict)
    # Motif spacing preferences (min, max gap between elements)
    spacing       : dict = field(default_factory=dict)


# ------------------------------------------------------------------------------
#  STEP 1: PARSE INPUT FILES
# ------------------------------------------------------------------------------

def parse_fasta_header(header: str) -> dict:
    """
    Extract structured metadata from FASTA header.
    Format: >name|seq_type|fold=X|log2fold=Y
    """
    parts = header.lstrip(">").split("|")
    info = {"raw_header": header, "name": parts[0]}

    # Infer response type from name
    name_lower = parts[0].lower()
    if "heat" in name_lower or "hsp" in name_lower:
        info["response_type"] = "heat"
    elif "wound" in name_lower or "pin" in name_lower or "win" in name_lower \
            or "wun" in name_lower or "lap" in name_lower or "pr10" in name_lower:
        info["response_type"] = "wound"
    else:
        info["response_type"] = "unknown"

    # Sequence window type
    info["seq_type"] = parts[1] if len(parts) > 1 else "unknown"

    # Activity values
    fold_val = log2_val = None
    for part in parts:
        m = re.match(r"fold=([\d.]+|NA)", part)
        if m and m.group(1) != "NA":
            try: fold_val = float(m.group(1))
            except ValueError: pass
        m2 = re.match(r"log2fold=([\d.]+|NA)", part)
        if m2 and m2.group(1) != "NA":
            try: log2_val = float(m2.group(1))
            except ValueError: pass

    info["fold"] = fold_val
    info["log2fold"] = log2_val
    return info


def load_fasta(fasta_path: str) -> list[PromoterRecord]:
    """Load and parse all promoter sequences from FASTA file."""
    records = []
    with open(fasta_path) as fh:
        content = fh.read()

    # Split on FASTA record boundaries
    blocks = re.split(r"(?=^>)", content, flags=re.MULTILINE)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.split("\n")
        header = lines[0]
        sequence = "".join(lines[1:]).upper().replace(" ", "")
        if not sequence:
            continue

        meta = parse_fasta_header(header)
        rec = PromoterRecord(
            name          = meta["name"],
            response_type = meta["response_type"],
            sequence      = sequence,
            fold          = meta["fold"],
            log2fold      = meta["log2fold"],
            seq_type      = meta["seq_type"],
            is_background = "Win3_12" in meta["name"],
        )
        records.append(rec)

    print(f"[FASTA] Loaded {len(records)} promoter sequences")
    for r in records:
        tag = " [BACKGROUND]" if r.is_background else ""
        fold_str = f"fold={r.fold}" if r.fold else "fold=NA"
        print(f"  {r.name:<45} | {r.response_type:<8} | {fold_str} | len={r.length}{tag}")
    return records


def _infer_response(categories: str) -> str:
    """Map database category string -> heat / wound / both / core / auxiliary."""
    if not isinstance(categories, str):
        return "other"
    cats = [c.strip().lower() for c in categories.split(";")]
    has_heat  = any("heat" in c for c in cats)
    has_wound = any(
        any(k in c for k in ["wound", "jasmonate", "ethylene", "meja"]) for c in cats
    )
    if has_heat and has_wound:
        return "both"
    if has_heat:
        return "heat"
    if has_wound:
        return "wound"
    # fallback to first matching key
    for c in cats:
        for key, resp in CATEGORY_RESPONSE.items():
            if key in c:
                return resp
    return "other"


def load_plantcare(path: str) -> list[CisElement]:
    """Load PlantCARE motif hits."""
    df = pd.read_csv(path)
    elements = []
    for _, row in df.iterrows():
        cats = str(row.get("categories", ""))
        resp = _infer_response(cats)
        seq  = str(row.get("matched_sequence", "")).strip().upper()
        if not seq or seq == "NAN":
            continue
        el = CisElement(
            name        = str(row.get("motif_name", "")),
            sequence    = seq,
            category    = cats,
            response    = resp,
            position    = int(row["distance_upstream_of_3prime_bp"])
                          if pd.notna(row.get("distance_upstream_of_3prime_bp")) else 0,
            strand      = str(row.get("strand", "+")),
            promoter_id = str(row.get("promoter_id", "")),
            source      = "PlantCARE",
            description = str(row.get("description", "")),
            score       = 1.2 if truthy(row.get("is_key_project_motif", "")) else 0.8,
        )
        elements.append(el)
    print(f"[PlantCARE] Loaded {len(elements)} motif hits")
    return elements


def load_plantpan(path: str) -> list[CisElement]:
    """Load PlantPAN4 motif hits."""
    df = pd.read_csv(path)
    elements = []
    for _, row in df.iterrows():
        cats = str(row.get("categories_inferred", ""))
        resp = _infer_response(cats)

        # Boost score for direct heat (HSF/HSE) and wound motifs
        score = 1.0
        if truthy(row.get("is_direct_heat_related_HSF_or_HSE", "no")):
            score = 2.0
        elif truthy(row.get("is_supporting_heat_or_stress_related", "no")):
            score = 1.5

        seq = str(row.get("matched_sequence", "")).strip().upper()
        if not seq or seq == "NAN":
            continue
        # PlantPAN4 stores matched sequence with context in mixed case; extract core
        core_seq = clean_dna(seq)
        if not core_seq:
            continue

        el = CisElement(
            name        = str(row.get("tf_id_or_motif_name", "")).split(";")[0],
            sequence    = core_seq,
            category    = cats,
            response    = resp,
            position    = int(row["distance_upstream_of_3prime_bp"])
                          if pd.notna(row.get("distance_upstream_of_3prime_bp")) else 0,
            strand      = str(row.get("strand", "+")),
            promoter_id = str(row.get("promoter_id", "")),
            source      = "PlantPAN4",
            description = str(row.get("tf_family", "")),
            score       = score,
        )
        elements.append(el)
    print(f"[PlantPAN4] Loaded {len(elements)} motif hits")
    return elements


def load_place(path: str) -> list[CisElement]:
    """Load PLACE motif hits."""
    df = pd.read_csv(path)
    elements = []
    for _, row in df.iterrows():
        cats = str(row.get("categories", ""))
        resp = _infer_response(cats)
        seq  = str(row.get("matched_sequence", "")).strip().upper()
        if not seq or seq == "NAN":
            continue
        el = CisElement(
            name        = str(row.get("place_identifier", "")),
            sequence    = seq,
            category    = cats,
            response    = resp,
            position    = int(row["distance_upstream_of_3prime_bp"])
                          if pd.notna(row.get("distance_upstream_of_3prime_bp")) else 0,
            strand      = str(row.get("strand", "+")),
            promoter_id = str(row.get("promoter_id", "")),
            source      = "PLACE",
            description = str(row.get("description", "")),
            score       = 1.5 if truthy(row.get("is_key_project_motif", "")) else 1.0,
        )
        elements.append(el)
    print(f"[PLACE]     Loaded {len(elements)} motif hits")
    return elements


# ------------------------------------------------------------------------------
#  STEP 2: LEARN PROMOTER ARCHITECTURE
# ------------------------------------------------------------------------------

def assign_zone(position: int, promoter_length: int = 1000) -> str:
    """
    Assign a cis-element to its functional zone.
    position = distance_upstream_of_3prime (positive = upstream from end).
    """
    # Normalise to distance from TSS (approx)
    # In these datasets, distance_upstream_of_3prime ~= distance from end of fragment
    # We treat distance from the TSS proxy as: promoter_length - position
    dist_from_start = promoter_length - position
    # Treat as upstream distance from TSS (negative)
    d = -dist_from_start
    for zone, (lo, hi) in ZONES.items():
        if lo <= d <= hi:
            return zone
    if d < -1000:
        return "distal_enhancer"
    if d > -1:
        return "core_promoter"
    return "unknown"


def learn_architecture(
    promoters : list[PromoterRecord],
    elements  : list[CisElement],
    min_activity_log2fold: Optional[float] = None,
) -> PromoterArchitecture:
    """
    Learn promoter architecture model from natural promoter data.

    This implements the GPro/literature framework:
    1. Zone-level motif frequency profiling
    2. Positional preference learning per response type
    3. Activity-weighted motif selection (log2fold weighting)
    4. Co-occurrence network construction
    5. Spacing preference extraction

    Based on:
    - Gurr & Rushton (2005): modular synthetic promoter framework
    - Koschmann et al. (2012): positional weight models for plant promoters
    - Yang et al. (2010): GPro2 synthetic promoter logic
    """
    print("\n[MODEL] Learning promoter architecture...")

    arch = PromoterArchitecture()

    # -- Build promoter_id -> PromoterRecord lookup
    prom_lookup = {}
    for p in promoters:
        keys = {p.name, normalise_identifier(p.name)}
        for key in re.split(r"[|;:,\s]+", p.name):
            if key.strip():
                keys.add(key.strip())
                keys.add(normalise_identifier(key))
        for key in keys:
            prom_lookup[key] = p

    def lookup_promoter(promoter_id: str) -> Optional[PromoterRecord]:
        raw = str(promoter_id).split("|")[0].strip()
        return prom_lookup.get(raw) or prom_lookup.get(normalise_identifier(raw))

    def use_for_training(prom: Optional[PromoterRecord]) -> bool:
        if prom is None or min_activity_log2fold is None:
            return True
        # Keep records without activity data and the background scaffold; otherwise filter low-activity records.
        if prom.is_background or prom.log2fold is None:
            return True
        return prom.log2fold >= min_activity_log2fold

    # -- 1. Zone-level frequency table
    zone_counts = defaultdict(lambda: defaultdict(float))
    for el in elements:
        # Find matching promoter record for activity weighting
        pid = el.promoter_id.split("|")[0].strip()
        prom = lookup_promoter(pid)
        if not use_for_training(prom):
            continue
        weight = prom.activity_weight if prom else 0.5

        plen = prom.length if prom else 1000
        zone = assign_zone(el.position, plen)
        zone_counts[zone][el.response] += el.score * (1 + weight)

    arch.zone_freq = {z: dict(rc) for z, rc in zone_counts.items()}

    # -- 2. Positional preference per response type
    pos_data = defaultdict(list)
    for el in elements:
        pid  = el.promoter_id.split("|")[0].strip()
        prom = lookup_promoter(pid)
        if not use_for_training(prom):
            continue
        plen = prom.length if prom else 1000
        # Normalise position to 0-1 (0=TSS, 1=distal)
        norm_pos = el.position / max(plen, 1)
        pos_data[el.response].append(norm_pos)

    arch.pos_dist = {}
    for resp, positions in pos_data.items():
        arr = np.array(positions)
        arch.pos_dist[resp] = {
            "mean" : float(np.mean(arr)),
            "std"  : float(np.std(arr)),
            "min"  : float(np.min(arr)),
            "max"  : float(np.max(arr)),
            "n"    : len(arr),
        }

    # -- 3. Collect heat and wound elements with quality filtering
    heat_pool  = []
    wound_pool = []
    core_pool  = []

    # Canonical HSE entries (from literature -- mandatory)
    heat_pool.extend([
        {"name": "HSE_canonical",  "sequence": HSE_CANONICAL,  "source": "literature",
         "score": 3.0, "description": "HSE - Heat Shock Element (Pelham 1982)"},
        {"name": "HSE_consensus",  "sequence": "AGAATCTTCT",   "source": "literature",
         "score": 3.0, "description": "Perfect inverted HSE nGAAnnTTCn"},
        {"name": "HSE_unit1",      "sequence": "GAAC",         "source": "literature",
         "score": 2.0, "description": "HSE half-site (HSF recognition)"},
        {"name": "HSE_unit2",      "sequence": "TTCT",         "source": "literature",
         "score": 2.0, "description": "HSE half-site complement"},
        {"name": "CCAAT_HSP",      "sequence": CCAAT_HSP,      "source": "literature",
         "score": 2.5, "description": "CCAAT-box cooperates with HSE (Bienz 1986)"},
        {"name": "DRECRT",         "sequence": DRECRT,         "source": "literature",
         "score": 2.0, "description": "DRE/CRT abiotic stress bridge element"},
    ])

    # Canonical wound entries (mandatory)
    wound_pool.extend([
        {"name": "W-box",          "sequence": WBOX_CONSENSUS, "source": "literature",
         "score": 3.0, "description": "W-box WRKY binding site (Eulgem 2000)"},
        {"name": "GCC_box",        "sequence": "AGCCGCC",      "source": "literature",
         "score": 2.5, "description": "GCC box ERF/DREB binding (wound/pathogen)"},
        {"name": "JA_TGACG",       "sequence": JARE_MOTIF,     "source": "literature",
         "score": 2.5, "description": "Jasmonate-responsive TGACG motif"},
        {"name": "PIN2_Tbox",      "sequence": PIN2_BOX,       "source": "literature",
         "score": 2.0, "description": "T/G-box Pin2 gene JA wound response"},
        {"name": "WUN_motif",      "sequence": "AAATTT",       "source": "literature",
         "score": 2.0, "description": "WUN motif wound-induced"},
        {"name": "MYC_bHLH",       "sequence": MYC_BOX,       "source": "literature",
         "score": 2.0, "description": "MYC bHLH JA signaling co-activator"},
    ])

    # Collect from database hits (activity-weighted)
    seen_seqs = set()
    for el in elements:
        if len(el.sequence) < 4 or len(el.sequence) > 50:
            continue
        seq = re.sub(r"[^ACGT]", "", el.sequence.upper())
        if not seq or seq in seen_seqs:
            continue

        pid   = el.promoter_id.split("|")[0].strip()
        prom  = lookup_promoter(pid)
        if not use_for_training(prom):
            continue
        w     = prom.activity_weight if prom else 0.5
        final_score = el.score * (1 + w)

        entry = {
            "name"       : el.name,
            "sequence"   : seq,
            "source"     : el.source,
            "score"      : final_score,
            "description": el.description,
            "promoter"   : pid,
        }

        if el.response in ("heat", "both"):
            heat_pool.append(entry)
            seen_seqs.add(seq)
        if el.response in ("wound", "both"):
            wound_pool.append(entry)
            seen_seqs.add(seq)
        if el.response == "core":
            core_pool.append(entry)

    # Core promoter elements (mandatory)
    core_pool.extend([
        {"name": "TATA_box",   "sequence": TATA_BOX,  "source": "literature",
         "score": 3.0, "description": "TATA box core promoter element"},
        {"name": "CAAT_box",   "sequence": CAAT_BOX,  "source": "literature",
         "score": 2.5, "description": "CAAT box upstream enhancer element"},
        {"name": "Inr_element","sequence": "TCATCA",  "source": "literature",
         "score": 1.5, "description": "Initiator element near TSS"},
    ])

    # Sort pools by score and deduplicate by sequence
    def deduplicate(pool):
        seen = {}
        for entry in sorted(pool, key=lambda x: x["score"], reverse=True):
            seq = entry["sequence"]
            if seq not in seen:
                seen[seq] = entry
        return list(seen.values())

    arch.heat_elements  = deduplicate(heat_pool)
    arch.wound_elements = deduplicate(wound_pool)
    arch.core_elements  = deduplicate(core_pool)

    # -- 4. Co-occurrence network
    # Elements co-occurring in same promoter
    prom_elements = defaultdict(list)
    for el in elements:
        pid = el.promoter_id.split("|")[0].strip()
        prom = lookup_promoter(pid)
        if not use_for_training(prom):
            continue
        prom_elements[pid].append(el.name)

    cooccur = defaultdict(set)
    for pid, names in prom_elements.items():
        for n1 in names:
            for n2 in names:
                if n1 != n2:
                    cooccur[n1].add(n2)
    arch.cooccurrence = {k: list(v) for k, v in cooccur.items()}

    # -- 5. GC content statistics
    promoters_for_stats = [p for p in promoters if use_for_training(p)] or promoters
    gc_vals = [p.gc_content for p in promoters_for_stats]
    arch.gc_mean   = float(np.mean(gc_vals))
    arch.gc_std    = float(np.std(gc_vals))
    arch.avg_length= float(np.mean([p.length for p in promoters_for_stats]))

    # -- Report
    print(f"  Heat elements collected:  {len(arch.heat_elements)}")
    print(f"  Wound elements collected: {len(arch.wound_elements)}")
    print(f"  Core elements collected:  {len(arch.core_elements)}")
    print(f"  Promoter GC mean/std:     {arch.gc_mean:.3f} +/- {arch.gc_std:.3f}")
    print(f"  Average promoter length:  {arch.avg_length:.0f} bp")

    # Zone preference summary
    print("\n  Zone frequency profile:")
    for zone, counts in arch.zone_freq.items():
        total = sum(counts.values())
        if total > 0:
            parts = ", ".join(f"{r}={v/total:.1%}" for r, v in
                              sorted(counts.items(), key=lambda x: -x[1]))
            print(f"    {zone:<22}: {parts}")

    return arch


# ------------------------------------------------------------------------------
#  STEP 3: BACKGROUND SEQUENCE PROCESSING (Win3.12T)
# ------------------------------------------------------------------------------

def get_background_sequence(promoters: list[PromoterRecord]) -> PromoterRecord:
    """Return Win3.12T as the scaffold backbone."""
    for p in promoters:
        if p.is_background:
            print(f"\n[BACKGROUND] Using {p.name} as scaffold")
            print(f"  Length: {p.length} bp | GC: {p.gc_content:.3f}")
            return p
    raise ValueError("Win3.12T background sequence not found in FASTA")


def find_motif_positions(sequence: str, motif: str) -> list[int]:
    """Return all start positions (0-based) of motif in sequence."""
    positions = []
    motif_upper = motif.upper()
    for i in range(len(sequence) - len(motif) + 1):
        if sequence[i:i + len(motif)] == motif_upper:
            positions.append(i)
    return positions


def reverse_complement(seq: str) -> str:
    """Return reverse complement of a DNA sequence."""
    comp = {"A": "T", "T": "A", "G": "C", "C": "G",
            "R": "Y", "Y": "R", "S": "S", "W": "W",
            "K": "M", "M": "K", "B": "V", "V": "B",
            "D": "H", "H": "D", "N": "N"}
    return "".join(comp.get(b, "N") for b in reversed(seq.upper()))


def calculate_motif_spacing_score(
    positions: list[int], ideal_spacing: tuple[int, int]
) -> float:
    """Score spacing between motif copies (HSE requires close spacing)."""
    if len(positions) < 2:
        return 1.0
    gaps = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
    lo, hi = ideal_spacing
    score = sum(1.0 if lo <= g <= hi else 0.5 for g in gaps) / len(gaps)
    return score


# ------------------------------------------------------------------------------
#  STEP 4: SYNTHETIC PROMOTER ASSEMBLY
# ------------------------------------------------------------------------------

def select_top_elements(
    pool   : list[dict],
    n      : int,
    min_len: int = 4,
    max_len: int = 30,
) -> list[dict]:
    """Select top-scoring elements from a pool with length filtering."""
    filtered = [
        e for e in pool
        if min_len <= len(e["sequence"]) <= max_len
        and re.match(r"^[ACGT]+$", e["sequence"])
    ]
    return sorted(filtered, key=lambda x: x["score"], reverse=True)[:n]


def insert_element_into_scaffold(
    scaffold : str,
    element  : str,
    position : int,
) -> str:
    """Insert a cis-element sequence at a given position in the scaffold."""
    position = max(0, min(position, len(scaffold)))
    return scaffold[:position] + element + scaffold[position:]


def check_no_stop_codons_frame(seq: str) -> bool:
    """
    Verify inserted sequence doesn't introduce stop codons in common frames.
    (Basic sanity check; full ORF analysis is out of scope here.)
    """
    stop_codons = {"TAA", "TAG", "TGA"}
    for frame in range(3):
        for i in range(frame, len(seq) - 2, 3):
            if seq[i:i+3] in stop_codons:
                return False
    return True


def calculate_gc(seq: str) -> float:
    seq = seq.upper()
    return (seq.count("G") + seq.count("C")) / max(len(seq), 1)


def prepare_scaffold_to_length(scaffold: str, target_len: int) -> str:
    """Return a scaffold of exactly target_len bp while preserving the 3' end/TSS-proximal end."""
    scaffold = clean_dna(scaffold)
    if target_len <= 0:
        raise ValueError("target_len must be positive")
    if not scaffold:
        raise ValueError("Background scaffold is empty after DNA cleaning")
    if len(scaffold) == target_len:
        return scaffold
    if len(scaffold) > target_len:
        # Preserve the 3' end because this script treats it as the TSS-proximal side.
        return scaffold[-target_len:]

    needed = target_len - len(scaffold)
    repeats = (needed // len(scaffold)) + 2
    filler = (scaffold * repeats)[-needed:]
    return filler + scaffold


def build_hse_cluster(n_hse: int, linker: str = "TTTTT") -> str:
    """Build an alternating HSE / reverse-complement HSE array with an exact linker length."""
    n_hse = max(1, int(n_hse))
    hse_unit = "AGAACTTCT"
    units = [hse_unit if i % 2 == 0 else reverse_complement(hse_unit) for i in range(n_hse)]
    return linker.join(units)


def build_wound_cluster(n_wound: int, rng: random.Random) -> tuple[str, list[str]]:
    """Build a wound module with a requested number of W-box-like motifs."""
    n_wound = max(1, int(n_wound))
    wbox_choices = ["TTGACC", "TTTGACT", "TTGACT", "TTTGACC"]
    wboxes = []
    for i in range(n_wound):
        wboxes.append(wbox_choices[i % len(wbox_choices)])
    spaced_wboxes = []
    for i, motif in enumerate(wboxes):
        spaced_wboxes.append(motif)
        if i != len(wboxes) - 1:
            spaced_wboxes.append("A" * rng.randint(10, 25))

    gcc_module = "TAAGAGCCGCC"
    ja_module = "TGACG" + "T" * 5 + "TGACG"
    gbox_module = "CACGTG"
    module = "".join(spaced_wboxes) + "A" * 7 + gcc_module + "A" * 7 + ja_module + "A" * 5 + gbox_module
    elements = [f"W-boxx{n_wound}", "GCC_box", "JA-TGACGx2", "G-box"]
    return module, elements


def insert_and_track(seq: str, inserted: list[dict], module: dict) -> str:
    """Insert a module and update previously recorded positions if this insertion shifts them."""
    position = max(0, min(int(module["position"]), len(seq)))
    module["position"] = position
    element = module["sequence"]
    for old in inserted:
        if old["position"] >= position:
            old["position"] += len(element)
    inserted.append(module)
    return insert_element_into_scaffold(seq, element, position)


def count_any(seq: str, motifs: list[str]) -> int:
    """Count motif occurrences for a family using exact string matching."""
    return sum(seq.count(m) for m in motifs if m)


def assemble_synthetic_promoter(
    background : PromoterRecord,
    arch       : PromoterArchitecture,
    seed       : int = 42,
    n_hse      : int = 3,          # number of HSE units in the HSE cluster
    n_wound    : int = 4,          # number of W-box-like motifs in the wound cluster
    n_bridge   : int = 2,          # number of DRE/CRT bridge elements
    target_len : int = 1000,
) -> dict:
    """
    Assemble a synthetic heat+wound dual-inducible promoter.

    The fixed version builds all modules first, shortens/pads the Win3.12T
    scaffold to leave exactly enough room for those modules, and then inserts
    modules without trimming them away. This makes the candidate configuration
    values (n_hse, n_wound, n_bridge) biologically and computationally active.
    """
    rng = random.Random(seed)

    print(f"\n[ASSEMBLY] Building dual heat+wound synthetic promoter on {background.name}")
    print(f"  Requested target length: {target_len} bp")
    print(f"  Configuration: HSE units={n_hse}, W-box motifs={n_wound}, DRE/CRT bridges={n_bridge}")

    # Select top database-derived elements with deterministic seed-based variation.
    top_heat_pool = select_top_elements(arch.heat_elements, 5, min_len=5, max_len=12)
    top_wound_pool = select_top_elements(arch.wound_elements, 5, min_len=5, max_len=15)
    extra_heat = rng.choice(top_heat_pool) if top_heat_pool else {"sequence": "GAAC", "source": "literature", "name": "fallback_HSE_half_site"}
    extra_wound = rng.choice(top_wound_pool) if top_wound_pool else {"sequence": "TTGAC", "source": "literature", "name": "fallback_W-box_core"}

    # ============================================================
    # MODULE 1: HSE cluster + optional DRE/CRT bridge
    # ============================================================
    hse_cluster = build_hse_cluster(n_hse=n_hse, linker="TTTTT")
    bridge_module = ((DRECRT + "AAA") * max(0, int(n_bridge)))
    heat_module = bridge_module + "CCAAT" + "T" * 7 + hse_cluster
    heat_elements = [f"HSEx{max(1, int(n_hse))}", "CCAAT_box"]
    if n_bridge > 0:
        heat_elements.insert(0, f"DRE/CRTx{int(n_bridge)}")

    # ============================================================
    # MODULE 2: Wound response cluster
    # ============================================================
    wound_module, wound_elements = build_wound_cluster(n_wound=n_wound, rng=rng)

    # ============================================================
    # MODULE 3: Core-proximal auxiliary module
    # ============================================================
    myc_myb_module = "CACATG" + "A" * 7 + "TAACGG"
    caat_module = "CCAAT" + "A" * 7 + "CCAACCC"
    core_module = (
        myc_myb_module + "A" * 7 + caat_module + "A" * 7 +
        extra_heat["sequence"] + "A" * 5 + extra_wound["sequence"]
    )

    # ============================================================
    # MODULE 4: TATA box
    # ============================================================
    tata_module = TATA_BOX

    modules_to_insert = [heat_module, wound_module, core_module, tata_module]
    total_insert_len = sum(len(m) for m in modules_to_insert)
    scaffold_len = target_len - total_insert_len
    if scaffold_len < 250:
        raise ValueError(
            f"target_len={target_len} bp is too short for the requested modules "
            f"({total_insert_len} bp inserted). Increase --target_length or reduce copy numbers."
        )

    scaffold = prepare_scaffold_to_length(background.sequence, scaffold_len)
    seq = scaffold
    inserted: list[dict] = []
    print(f"  Background scaffold adjusted from {background.length} to {len(scaffold)} bp")
    print(f"  Total inserted module length: {total_insert_len} bp")

    # Insertion coordinates are based on the current working sequence. Lower-zone
    # insertions are done first; insert_and_track updates previously recorded
    # coordinates whenever later operations shift them.
    distal_pos = rng.randint(0, max(1, int(0.10 * len(seq))))
    seq = insert_and_track(seq, inserted, {
        "module"   : "HSE cluster + CCAAT + DRE/CRT bridge",
        "sequence" : heat_module,
        "position" : distal_pos,
        "zone"     : "distal_enhancer",
        "function" : "heat_induction",
        "elements" : heat_elements,
        "TF_binding": ["HSF_trimer", "NF-Y", "DREB"],
    })
    print(f"  [MODULE 1] Heat module inserted at position {distal_pos}")

    proximal_pos = rng.randint(int(0.30 * len(seq)), int(0.50 * len(seq)))
    seq = insert_and_track(seq, inserted, {
        "module"   : "Wound response cluster",
        "sequence" : wound_module,
        "position" : proximal_pos,
        "zone"     : "proximal_enhancer",
        "function" : "wound_induction",
        "elements" : wound_elements,
        "TF_binding": ["WRKY_TFs", "ERF_TFs", "TGA_TFs", "MYC2/MYC3"],
    })
    print(f"  [MODULE 2] Wound module inserted at position {proximal_pos}")

    core_pos = rng.randint(int(0.65 * len(seq)), int(0.80 * len(seq)))
    seq = insert_and_track(seq, inserted, {
        "module"   : "Core proximal + MYC/MYB + database-derived motifs",
        "sequence" : core_module,
        "position" : core_pos,
        "zone"     : "core_proximal",
        "function" : "dual_heat_wound_auxiliary",
        "elements" : ["MYC_box", "MYB_box", "CAAT_box", extra_heat["sequence"], extra_wound["sequence"]],
        "TF_binding": ["MYC2/MYC3", "MYB_TFs", "NF-Y"],
        "db_source": {
            "heat"  : extra_heat.get("source", "literature"),
            "wound" : extra_wound.get("source", "literature"),
            "heat_name": extra_heat.get("name", "unknown"),
            "wound_name": extra_wound.get("name", "unknown"),
        },
    })
    print(f"  [MODULE 3] Core-proximal module inserted at position {core_pos}")

    # Place TATA so its start is approximately 35 bp upstream of the final 3' end.
    tata_pos = max(0, len(seq) + len(tata_module) - 35)
    seq = insert_and_track(seq, inserted, {
        "module"   : "TATA box",
        "sequence" : tata_module,
        "position" : tata_pos,
        "zone"     : "core_promoter",
        "function" : "transcription_initiation",
        "elements" : ["TATA_box"],
        "TF_binding": ["TBP (TATA-binding protein)"],
    })
    print(f"  [MODULE 4] TATA box inserted at position {tata_pos}")

    if len(seq) != target_len:
        raise RuntimeError(f"Internal length error: expected {target_len} bp, produced {len(seq)} bp")

    # -- Final QC
    final_gc = calculate_gc(seq)
    hse_count = count_any(seq, ["AGAACTTCT", reverse_complement("AGAACTTCT"), "GAAC", "TTCT", "AGAAC", "TTCTA"])
    wbox_count = count_any(seq, WBOX_VARIANTS + [WBOX_CONSENSUS])
    tata_count = count_any(seq, TATA_VARIANTS + [TATA_BOX])
    caat_count = count_any(seq, ["CCAAT", "CAAT"])

    gc_ok    = 0.30 <= final_gc <= 0.60   # broad plant promoter sanity range
    tata_ok  = tata_count > 0
    hse_ok   = hse_count >= max(1, min(3, int(n_hse)))
    wbox_ok  = wbox_count >= max(1, min(2, int(n_wound)))

    return {
        "sequence"       : seq,
        "length"         : len(seq),
        "gc_content"     : round(final_gc, 4),
        "modules"        : inserted,
        "qc"             : {
            "gc_in_range"  : gc_ok,
            "tata_present" : tata_ok,
            "hse_present"  : hse_ok,
            "wbox_present" : wbox_ok,
            "hse_count"    : hse_count,
            "wbox_count"   : wbox_count,
            "tata_count"   : tata_count,
            "caat_count"   : caat_count,
            "all_pass"     : gc_ok and tata_ok and hse_ok and wbox_ok,
        },
        "background"     : background.name,
        "design_logic"   : (
            f"Modular assembly: HSEx{n_hse} + DRE/CRTx{n_bridge} heat module; "
            f"W-boxx{n_wound}+GCC+JA wound module; MYC/MYB+CAAT auxiliary module; "
            "TATA core promoter on Win3.12T scaffold"
        ),
    }


# ------------------------------------------------------------------------------
#  STEP 5: GENERATE MULTIPLE CANDIDATES
# ------------------------------------------------------------------------------

def generate_candidates(
    background : PromoterRecord,
    arch       : PromoterArchitecture,
    n          : int = 5,
    target_len : int = 1000,
    base_seed  : int = 42,
) -> list[dict]:
    """
    Generate n synthetic promoter candidates with variation.

    Each candidate differs in:
    - HSE copy number (2-4)
    - W-box spacing and orientation
    - Additional database-derived elements from top-scoring hits
    - Random seed for element ordering
    """
    candidates = []
    configs = [
        {"n_hse": 3, "n_wound": 3, "bridge": True,  "seed": 42,  "label": "balanced"},
        {"n_hse": 4, "n_wound": 3, "bridge": True,  "seed": 77,  "label": "heat_biased"},
        {"n_hse": 2, "n_wound": 5, "bridge": True,  "seed": 123, "label": "wound_biased"},
        {"n_hse": 3, "n_wound": 4, "bridge": False, "seed": 55,  "label": "no_bridge"},
        {"n_hse": 4, "n_wound": 4, "bridge": True,  "seed": 99,  "label": "maximum"},
    ]

    for i in range(n):
        cfg = configs[i % len(configs)]
        print(f"\n  Building candidate {i+1}/{n} [{cfg['label']}] ...")
        result = assemble_synthetic_promoter(
            background = background,
            arch       = arch,
            seed       = base_seed + cfg["seed"] + i,
            n_hse      = cfg["n_hse"],
            n_wound    = cfg["n_wound"],
            n_bridge   = 2 if cfg["bridge"] else 0,
            target_len = target_len,
        )
        result["candidate_id"]  = i + 1
        result["label"]         = cfg["label"]
        result["config"]        = {**cfg, "target_length": target_len, "base_seed": base_seed}
        candidates.append(result)

    return candidates


# ------------------------------------------------------------------------------
#  STEP 6: SCORING & RANKING
# ------------------------------------------------------------------------------

def score_promoter(candidate: dict, arch: PromoterArchitecture) -> float:
    """
    Score a synthetic promoter candidate with a rule-based sanity score.

    This is not an expression-strength prediction. It rewards motif coverage,
    reasonable GC content, length control, and similarity to the natural promoter
    GC profile.
    """
    qc = candidate["qc"]
    score = 0.0

    # -- QC bonuses
    if qc["tata_present"]: score += 15.0
    if qc["hse_present"]:  score += 20.0
    if qc["wbox_present"]: score += 20.0
    if qc["gc_in_range"]:  score += 10.0

    # -- Motif density bonuses, capped to prevent runaway scores.
    score += min(qc.get("hse_count", 0) * 4.0, 32.0)
    score += min(qc.get("wbox_count", 0) * 4.0, 28.0)
    score += min(qc.get("caat_count", 0) * 1.5, 9.0)

    # -- GC proximity to natural promoter mean.
    gc_dev = abs(candidate["gc_content"] - arch.gc_mean)
    score += max(0.0, 10.0 - gc_dev * 100.0)

    # -- Element diversity and length control.
    score += len(candidate["modules"]) * 3.0
    if candidate["length"] == candidate.get("config", {}).get("target_length", candidate["length"]):
        score += 5.0
    elif 700 <= candidate["length"] <= 1050:
        score += 3.0

    return round(score, 2)


# ------------------------------------------------------------------------------
#  STEP 7: OUTPUT REPORTS
# ------------------------------------------------------------------------------

def write_fasta(candidates: list[dict], prefix: str):
    """Write synthetic promoter sequences as FASTA."""
    path = Path(prefix + "_sequences.fasta")
    with open(path, "w", encoding="utf-8") as fh:
        for c in candidates:
            rank   = c.get("rank", c["candidate_id"])
            label  = c.get("label", "")
            score  = c.get("score", 0)
            gc     = c.get("gc_content", 0)
            fh.write(
                f">SynPromoter_Chestnut_HeatWound_rank{rank}_{label}"
                f"|score={score}|gc={gc:.3f}"
                f"|background=Win3_12T|target=heat+wound_dual_inducible\n"
            )
            seq = c["sequence"]
            for i in range(0, len(seq), 70):
                fh.write(seq[i:i+70] + "\n")
    print(f"[OUTPUT] FASTA written: {path}")
    return path


def write_report(
    candidates     : list[dict],
    arch           : PromoterArchitecture,
    promoters      : list[PromoterRecord],
    prefix         : str,
):
    """Write full human-readable design report."""
    path = Path(prefix + "_report.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("=" * 80 + "\n")
        fh.write("SYNTHETIC PROMOTER DESIGN REPORT\n")
        fh.write("Target: Dual Heat + Wound Inducible Promoter for Chestnut (Castanea)\n")
        fh.write("=" * 80 + "\n\n")

        fh.write("--- INPUT DATA SUMMARY ---\n")
        fh.write(f"  Promoter sequences: {len(promoters)}\n")
        heat_p  = [p for p in promoters if p.response_type == "heat"]
        wound_p = [p for p in promoters if p.response_type == "wound"]
        fh.write(f"  Heat promoters:     {len(heat_p)}\n")
        for p in heat_p:
            fh.write(f"    {p.name} (fold={p.fold}, log2fold={p.log2fold})\n")
        fh.write(f"  Wound promoters:    {len(wound_p)}\n")
        for p in wound_p:
            fh.write(f"    {p.name} (fold={p.fold}, log2fold={p.log2fold})\n")
        fh.write(f"\n  Background scaffold: Win3.12T (wound-responsive chestnut)\n")

        fh.write("\n--- ARCHITECTURE MODEL ---\n")
        fh.write(f"  GC content of training set: {arch.gc_mean:.3f} +/- {arch.gc_std:.3f}\n")
        fh.write(f"  Average promoter length:    {arch.avg_length:.0f} bp\n")
        fh.write(f"  Heat elements catalogued:   {len(arch.heat_elements)}\n")
        fh.write(f"  Wound elements catalogued:  {len(arch.wound_elements)}\n")
        fh.write(f"  Core elements:              {len(arch.core_elements)}\n")
        fh.write("\n  Top heat elements (by activity-weighted score):\n")
        for e in arch.heat_elements[:8]:
            fh.write(f"    [{e['score']:.2f}] {e['sequence']:<15} | {e['name']:<30} | {e['source']}\n")
        fh.write("\n  Top wound elements (by activity-weighted score):\n")
        for e in arch.wound_elements[:8]:
            fh.write(f"    [{e['score']:.2f}] {e['sequence']:<15} | {e['name']:<30} | {e['source']}\n")

        fh.write("\n--- DESIGN LOGIC (Research Basis) ---\n")
        fh.write("""
  The synthetic promoter is assembled using a modular grammar approach:

  MODULE 1 -- HSE CLUSTER (distal, -1000 to -700):
    * 3x inverted HSE units (nGAAnnTTCn) with 5bp spacers
    * Activated by HSF trimer upon heat stress
    * CCAAT box placed immediately 5' of HSE cluster (cooperative with NF-Y)
    * DRE/CRT element bridges heat and abiotic stress responses
    Reference: Pelham (1982), Liu et al. (2008), Bienz & Pelham (1986)

  MODULE 2 -- WOUND CLUSTER (proximal enhancer, -700 to -350):
    * W-box pair (TTGACC / TTTGACT) bound by WRKY transcription factors
    * GCC box for ERF/DREB binding (wound + pathogen response)
    * JA-responsive TGACG doublet (as-1/TGA binding; jasmonate signal)
    Reference: Eulgem et al. (2000), Gurr & Rushton (2005), Reddy et al. (2002)

  MODULE 3 -- CORE PROXIMAL (-350 to -100):
    * MYC bHLH element (MYC2/MYC3; JA signaling co-activator)
    * MYB binding site (drought/wound cross-talk)
    * CAAT box (general transcriptional enhancer)
    * Top database-derived heat/wound elements (PlantCARE/PLACE/PlantPAN4)
    Reference: Koschmann et al. (2012), Boter et al. (2004)

  MODULE 4 -- TATA BOX (-30):
    * Canonical TATAAAT core element
    * Recognized by TBP; positions transcription start
    Reference: standard core promoter element

  SCAFFOLD: Win3.12T (Castanea wound-responsive background)
    * Preserves native regulatory spacing of chestnut
    * Wound-responsive endogenous elements retained
    * Background length is taken from the FASTA input and adjusted computationally to the target design length
""")

        fh.write("--- CANDIDATE RANKINGS ---\n\n")
        for c in candidates:
            fh.write(f"  Rank {c['rank']} -- {c['label']} (Score: {c['score']})\n")
            fh.write(f"  {'Candidate ID':<20}: {c['candidate_id']}\n")
            fh.write(f"  {'Length':<20}: {c['length']} bp\n")
            fh.write(f"  {'GC content':<20}: {c['gc_content']:.3f}\n")
            fh.write(f"  {'QC status':<20}: {'PASS' if c['qc']['all_pass'] else 'PARTIAL'}\n")
            fh.write(f"    TATA present : {c['qc']['tata_present']}\n")
            fh.write(f"    HSE present  : {c['qc']['hse_present']}\n")
            fh.write(f"    W-box present: {c['qc']['wbox_present']}\n")
            fh.write(f"    GC in range  : {c['qc']['gc_in_range']}\n")
            fh.write(f"    HSE count    : {c['qc'].get('hse_count', 'NA')}\n")
            fh.write(f"    W-box count  : {c['qc'].get('wbox_count', 'NA')}\n")
            fh.write(f"    TATA count   : {c['qc'].get('tata_count', 'NA')}\n")
            fh.write(f"    CAAT count   : {c['qc'].get('caat_count', 'NA')}\n")
            fh.write(f"\n  Inserted Modules:\n")
            for m in c["modules"]:
                fh.write(f"    [{m['zone']:<22}] {m['module']}\n")
                fh.write(f"      Function : {m['function']}\n")
                fh.write(f"      Elements : {', '.join(m['elements'])}\n")
                fh.write(f"      TF binding: {', '.join(m['TF_binding'])}\n")
                fh.write(f"      Position : {m['position']}\n")
                fh.write(f"      Sequence : {m['sequence'][:60]}{'...' if len(m['sequence'])>60 else ''}\n")
            fh.write(f"\n  Sequence (first 120 bp):\n  {c['sequence'][:120]}...\n")
            fh.write("\n" + "-" * 60 + "\n\n")

        fh.write("--- RECOMMENDED NEXT STEPS ---\n")
        fh.write("""
  1. EXPERIMENTAL VALIDATION:
     * Clone top 2 candidates into pBI121 or pK2GW7 Gateway vector
     * Fuse to GUS/GFP reporter gene
     * Transform into chestnut via Agrobacterium or biolistics
     * Test with heat stress (37-42degC, 1h) and mechanical wounding

  2. IN SILICO VERIFICATION:
     * Run sequences through PlantPAN4 / PlantCARE / PLACE online
     * Confirm HSE and W-box hits are detected by databases
     * Check for unintended binding sites (silencers)
     * Run through FIMO (MEME suite) against Arabidopsis TF motif database

  3. FURTHER OPTIMIZATION:
     * Increase HSE copy number (3->5) for stronger heat response
     * Add second W-box cluster for wound cooperativity
     * Test different spacer lengths between HSE units (5bp vs 10bp)
     * Add Ocs element (octopine synthase) for enhanced wound expression

  4. CHESTNUT-SPECIFIC CONSIDERATIONS:
     * Verify codon usage and sequence context for Castanea sp.
     * Consider native Castanea HSF binding motifs if available
     * Cross-reference with Castanea mollissima transcriptome data
     * Test in chestnut callus culture before whole-plant transformation
""")

    print(f"[OUTPUT] Report written: {path}")
    return path


def write_json_summary(candidates: list[dict], prefix: str):
    """Write machine-readable JSON summary."""
    path = Path(prefix + "_summary.json")
    # Sanitise for JSON serialisation
    clean = []
    for c in candidates:
        cc = {k: v for k, v in c.items() if k != "sequence"}
        cc["sequence_preview"] = c["sequence"][:100] + "..."
        clean.append(cc)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, default=str)
    print(f"[OUTPUT] JSON summary written: {path}")
    return path


def write_element_catalog(arch: PromoterArchitecture, prefix: str):
    """Write the full cis-element catalog used in design."""
    path = Path(prefix + "_element_catalog.tsv")
    rows = []
    for e in arch.heat_elements:
        rows.append({**e, "response": "heat"})
    for e in arch.wound_elements:
        rows.append({**e, "response": "wound"})
    for e in arch.core_elements:
        rows.append({**e, "response": "core"})
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["sequence"])
    df = df.sort_values(["response", "score"], ascending=[True, False])
    df.to_csv(path, sep="\t", index=False)
    print(f"[OUTPUT] Element catalog written: {path}")
    return path


# ------------------------------------------------------------------------------
#  MAIN PIPELINE
# ------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="design.py -- Synthetic Promoter Designer for Chestnut",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("--fasta",      required=True,
                        help="FASTA file with promoter sequences")
    parser.add_argument("--plantcare",  required=True,
                        help="PlantCARE motif hits CSV")
    parser.add_argument("--plantpan",   required=True,
                        help="PlantPAN4 motif hits CSV")
    parser.add_argument("--place",      required=True,
                        help="PLACE motif hits CSV")
    parser.add_argument("--output_prefix", default="synthetic_promoter",
                        help="Output file prefix (default: synthetic_promoter)")
    parser.add_argument("--n_candidates",  type=int, default=5,
                        help="Number of candidate promoters to generate (default: 5)")
    parser.add_argument("--target_length", type=int, default=1000,
                        help="Target synthetic promoter length in bp (default: 1000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--min_activity_log2fold", type=float, default=None,
                        help="Optional minimum log2fold threshold for using promoter-derived motif hits in architecture learning")

    args = parser.parse_args()

    print("=" * 70)
    print("  SYNTHETIC PROMOTER DESIGNER -- Chestnut Heat+Wound Dual Inducible")
    print("  Based on GPro/literature architecture learning framework")
    print("=" * 70 + "\n")

    # -- Step 1: Load data
    print("STEP 1: Loading input data")
    print("-" * 40)
    promoters = load_fasta(args.fasta)
    elements_care = load_plantcare(args.plantcare)
    elements_pan  = load_plantpan(args.plantpan)
    elements_place = load_place(args.place)
    all_elements  = elements_care + elements_pan + elements_place
    print(f"  Total cis-elements loaded: {len(all_elements)}")

    # -- Step 2: Learn architecture
    print("\nSTEP 2: Learning promoter architecture")
    print("-" * 40)
    arch = learn_architecture(
        promoters,
        all_elements,
        min_activity_log2fold=args.min_activity_log2fold,
    )

    # -- Step 3: Get background scaffold
    print("\nSTEP 3: Preparing background scaffold")
    print("-" * 40)
    background = get_background_sequence(promoters)

    # -- Step 4: Generate candidates
    print("\nSTEP 4: Generating synthetic promoter candidates")
    print("-" * 40)
    candidates = generate_candidates(
        background = background,
        arch       = arch,
        n          = args.n_candidates,
        target_len = args.target_length,
        base_seed  = args.seed,
    )

    # -- Step 5: Score and rank
    print("\nSTEP 5: Scoring and ranking candidates")
    print("-" * 40)
    for c in candidates:
        c["score"] = score_promoter(c, arch)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    for i, c in enumerate(candidates):
        c["rank"] = i + 1
        qc_flag = "✓ PASS" if c["qc"]["all_pass"] else "~ PARTIAL"
        print(f"  Rank {i+1}: [{c['label']:<15}] score={c['score']:6.1f} | "
              f"gc={c['gc_content']:.3f} | len={c['length']} | {qc_flag}")

    # -- Step 6: Write outputs
    print("\nSTEP 6: Writing outputs")
    print("-" * 40)
    fasta_path   = write_fasta(candidates, args.output_prefix)
    report_path  = write_report(candidates, arch, promoters, args.output_prefix)
    json_path    = write_json_summary(candidates, args.output_prefix)
    catalog_path = write_element_catalog(arch, args.output_prefix)

    # -- Final summary
    print("\n" + "=" * 70)
    print("  DESIGN COMPLETE")
    print("=" * 70)
    best = candidates[0]
    print(f"\n  TOP CANDIDATE: Rank 1 [{best['label']}]")
    print(f"  Score        : {best['score']}")
    print(f"  Length       : {best['length']} bp")
    print(f"  GC content   : {best['gc_content']:.3f}")
    print(f"  QC status    : {'ALL PASS ✓' if best['qc']['all_pass'] else 'PARTIAL'}")
    print(f"\n  Architecture summary:")
    for m in best["modules"]:
        print(f"    [{m['zone']:<22}] {m['module']}")
    print(f"\n  Output files:")
    print(f"    {fasta_path}")
    print(f"    {report_path}")
    print(f"    {json_path}")
    print(f"    {catalog_path}")
    print()
    print("  Next step: Validate top 2 candidates experimentally")
    print("  Recommended: Clone into GUS/GFP reporter + transform chestnut")
    print()


if __name__ == "__main__":
    main()
