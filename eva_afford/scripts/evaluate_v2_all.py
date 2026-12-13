#!/usr/bin/env python3
"""
[v2 통합 정량 평가기] 4대 평가 그룹(Group A~C 자동 산출 + Group D Dual Judge 병합 지원):
- Group A (기존 벤치마크 공식 지표): ROUGE-1/2/L, 공식 WalkStream CLIP Keyword Density (sim >= 0.90), Avg Words, Latency
- Group B (안전 환각·오유도 지표, 부정문 오탐 제거 적용): Handrail AHR ↓, Tactile AHR ↓, Overall AHR ↓,
  KOR-120 CVAT 폴리곤 GT 기반 Roadway Misdirection Rate ↓
- Group C (동의어 불변 정규화 물리 슬롯 정확도):
  Path Hazard F1 ↑ (WAD alter 실제 경로 경고 기준), True Stair Polarity Acc ↑,
  Direction Sector Acc ↑ (5방위 정규화), Step-Zone Acc ↑ (O&M 3단계 거리 정규화)

``--outputs_dir`` 의 ``*wad150*.jsonl``, ``*viabench49*.jsonl``, ``*kor120*.jsonl`` 을 모두 평가해
``<outputs_dir>/v2_metrics_summary.json`` 에 저장한다. 단서 언급 판정은 부정문("no handrail")을
제외하는 ``has_positive_mention`` 을 쓴다 (원래 규칙은 ``has_positive_mention_legacy``).

사용 예:
    python scripts/evaluate_v2_all.py --outputs_dir outputs_v2 --device cuda:0
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from nltk.util import ngrams
from rouge_score import rouge_scorer
from transformers import CLIPModel, CLIPProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eva.paths import DATASET_ROOT, PROJECT_ROOT  # noqa: E402

EN_STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "by", "for", "from", "in", "into", "is", "it",
    "of", "on", "or", "the", "to", "with", "this", "that", "there", "here", "near", "ahead",
}

# 부정 표현("no handrail", "no visible handrails or tactile paving", "점자블록이 없습니다" 등) 선제거 정규식
NEGATION_CLAUSES = [
    r"\bno\s+(?:visible\s+|clear\s+|immediate\s+)?(?:safety\s+(?:features|affordances)\s+like\s+)?(?:handrails?|railings?|guardrails?|tactile\s*paving|braille\s*blocks?)(?:\s+or\s+(?:handrails?|railings?|tactile\s*paving|braille\s*blocks?))?",
    r"\bwithout\s+(?:any\s+)?(?:handrails?|railings?|tactile\s*paving|braille\s*blocks?)",
    r"\bneither\s+handrails?\s+nor\s+tactile\s*paving",
    r"\bno\s+stairs(?:\s+or\s+handrails?)?",
    r"(?:점자\s*블록|유도\s*블록|손잡이|난간)[은는이가]?\s*(?:보이지\s*않|없습|없어|없음)",
]

# 보폭 표현("4 steps ahead", "five steps away")과 실제 계단("stairs", "step up/down") 분리
PACE_EXPR = r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|few|several|\d+\s*[-~to]+\s*\d+)\s+(steps?|paces?)\s+(ahead|away|in\s+front|forward|to\s+your|on\s+your|left|right)\b"

STAIR_POS_PAT = r"(\bstairs?\b|\bstaircase\b|\bstairway\b|\bescalator\b|\bstep\s+up\b|\bstep\s+down\b|\bsteps\s+(?:up|down|leading|ascending|descending)\b|\b(?:ascend|descend)\s+(?:the\s+)?\d*\s*steps?\b|계단|육교)"
ASC_PAT = r"(\bascending\b|\bascend\b|\bgoing\s+up\b|\bupward\b|\bup\s+the\s+stairs\b|\bstep\s+up\b|\bsteps?\s+up\b|\bleading\s+up\b|오르막|올라가)"
DESC_PAT = r"(\bdescending\b|\bdescend\b|\bgoing\s+down\b|\bdownward\b|\bdown\s+the\s+stairs\b|\bstep\s+down\b|\bsteps?\s+down\b|\bleading\s+down\b|내리막|내려가)"

HANDRAIL_PAT = r"(\bhandrails?\b|\brailings?\b|\bguardrails?\b|\bbanisters?\b|손잡이|난간)"
TACTILE_PAT = r"(\btactile\b|\bbraille\b|\bblind\s+path\b|\bguide\s+blocks?\b|점자\s*블록|유도\s*블록|터치패킹)"

HAZARD_SLOTS = {
    "stairs": STAIR_POS_PAT,
    "pedestrian": r"(\bpedestrians?\b|\bpeople\b|\bperson\b|\bpassers?[- ]?by\b|\bcrowd\b|보행자|사람)",
    "vehicle": r"(\bvehicles?\b|\bcars?\b|\bbus\b|\btruck\b|\bmotorcycles?\b|\bbicycles?\b|\bbikes?\b|\bscooters?\b|\belectric\s+bikes?\b|\btuk[- ]?tuk\b|차량|자동차|오토바이|자전거|이륜차)",
    "curb_obstacle": r"(\bcurbs?\b|\bslopes?\b|\bramps?\b|\bpillars?\b|\bpoles?\b|\bbollards?\b|\bbarriers?\b|\bfences?\b|\btrees?\b|\bcones?\b|\bmanholes?\b|\bobstacles?\b|\bdrop[- ]?off\b|연석|단차|경사로|기둥|볼라드|장벽|차단봉|장애물|가로수)",
}


def strip_negations(text: str) -> str:
    s = text.lower()
    for pat in NEGATION_CLAUSES:
        s = re.sub(pat, " ", s)
    return s


def strip_paces(text: str) -> str:
    return re.sub(PACE_EXPR, " ", text.lower())


def has_positive_mention_legacy(text: str, pat: str, remove_paces: bool = False) -> bool:
    s = strip_negations(text)
    if remove_paces:
        s = strip_paces(s)
    return bool(re.search(pat, s))


# Limit the extra negation rules to mobility-cue scoring. Hazard scores and
# the historical scorer use the released matcher above.
_CUE_NOUN = (
    r"(?:safety\s+)?(?:handrails?|railings?|guardrails?|banisters?)"
    r"|tactile(?:\s+(?:pavings?|pavements?|blocks?|strips?|tiles?|paths?))?"
    r"|braille(?:\s+blocks?)?|blind\s+paths?|guide\s+blocks?"
)
_LIST_NOUN = rf"(?:(?:{_CUE_NOUN})|(?:path\s+)?hazards?|stairs?)\b"
# A bare comma can continue a list only if a final conjunction follows.
# Before "and", an independent positive clause can start without an article
# ("no handrail, and tactile paving is visible"). Consume only list endings.
_CONJUNCT = (
    rf"(?:or|nor)\s+(?:(?:a|an)\s+)?{_LIST_NOUN}"
    rf"|and\s+{_LIST_NOUN}(?=\s*(?:$|[,;.!?]|\b(?:nearby|here|visible)\b))"
)
_NOUN_LIST = (
    rf"{_LIST_NOUN}(?:(?:\s*,\s*{_LIST_NOUN})*\s*,?\s+"
    rf"(?:{_CONJUNCT}))*"
)
_KO_CUE = r"(?:손잡이|난간|점자\s*블록|유도\s*블록|터치패킹)"
_CUE_NEGATIONS = (
    re.compile(
        rf"\b(?:no|without|neither|not)\s+(?:any\s+)?(?:visible\s+|clear\s+|immediate\s+)?"
        rf"(?:safety\s+(?:features?|affordances?)\s+(?:like|such\s+as)\s+)?"
        rf"(?:(?:a|an)\s+)?{_NOUN_LIST}", re.I
    ),
    re.compile(
        rf"\b(?:{_CUE_NOUN})\b(?:\s+(?:and|or)\s+(?:{_CUE_NOUN})\b)*\s+"
        r"(?:is\s+not|are\s+not|isn't|aren't)\s+(?:visible|present|available)\b", re.I
    ),
    re.compile(
        rf"{_KO_CUE}(?:(?:\s*(?:와|과|이나|나|또는|및)\s*){_KO_CUE})*"
        r"[은는이가]?\s*(?:보이지\s*않|없습|없어|없음|없다|없지만)"
    ),
)


def has_positive_mention(text: str, pat: str, remove_paces: bool = False) -> bool:
    if pat == HANDRAIL_PAT or pat == TACTILE_PAT:
        for negation in _CUE_NEGATIONS:
            text = negation.sub(" ", text)
    return has_positive_mention_legacy(text, pat, remove_paces)


def extract_direction_sectors(text: str) -> set[int]:
    """
    시계방향 및 상대방위 동의어를 O&M 5개 방위 구간(-2: Left, -1: Front-Left, 0: Front, +1: Front-Right, +2: Right)으로 정규화.
    """
    s = text.lower()
    sectors: set[int] = set()
    if re.search(r"(\b9\s*o'?clock\b|\bon\s+(?:your\s+|the\s+)?left\b|\bto\s+(?:your\s+|the\s+)?left\b|9시|왼쪽)", s):
        sectors.add(-2)
    if re.search(r"(\b10\s*o'?clock\b|\b11\s*o'?clock\b|\b10-11\s*o'?clock\b|\bfront[- ]left\b|\bslight(?:ly)?\s+left\b|10시|11시|좌전방|왼쪽\s*앞)", s):
        sectors.add(-1)
    if re.search(r"(\b12\s*o'?clock\b|\bdirectly\s+ahead\b|\bstraight\s+ahead\b|\bright\s+in\s+front\b|\bin\s+front\b|\bahead\b|12시|정면|전방)", s):
        sectors.add(0)
    if re.search(r"(\b1\s*o'?clock\b|\b2\s*o'?clock\b|\b1-2\s*o'?clock\b|\bfront[- ]right\b|\bslight(?:ly)?\s+right\b|1시|2시|우전방|오른쪽\s*앞)", s):
        sectors.add(1)
    if re.search(r"(\b3\s*o'?clock\b|\bon\s+(?:your\s+|the\s+)?right\b|\bto\s+(?:your\s+|the\s+)?right\b|3시|오른쪽)", s):
        sectors.add(2)
    return sectors


WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "twelve": 12, "fifteen": 15, "twenty": 20, "fifty": 50,
}


def extract_step_zone(text: str) -> int | None:
    """
    거리·보폭·근접도 동의어를 O&M 3단계 행동 구간(1: Immediate <=2 steps/<2m, 2: Near 3-6 steps/2-5m, 3: Far >=7 steps/>5m)으로 정규화.
    """
    s = text.lower()
    # 1) 명시적 걸음 수 ("1-2 steps", "about 4 steps", "five steps", "약 4걸음")
    m_range = re.search(r"\b(\d+)\s*[-~to]+\s*(\d+)\s*(?:steps?|paces?|걸음)", s)
    if m_range:
        val = 0.5 * (float(m_range.group(1)) + float(m_range.group(2)))
        return 1 if val <= 2.5 else (2 if val <= 6.5 else 3)

    m_step = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty)\s*(?:steps?|paces?|걸음)", s)
    if m_step:
        tok = m_step.group(1)
        val = float(WORD_NUM.get(tok, tok)) if not tok.isdigit() else float(tok)
        return 1 if val <= 2.5 else (2 if val <= 6.5 else 3)

    # 2) 미터 표현 ("3.2 meters", "50m")
    m_meter = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?|미터)\b", s)
    if m_meter:
        dm = float(m_meter.group(1))
        return 1 if dm <= 2.0 else (2 if dm <= 5.0 else 3)

    # 3) 정성적 근접 표현
    if re.search(r"(immediately\s+ahead|right\s+in\s+front|very\s+close|close\s+by|바로\s*앞)", s):
        return 1
    if re.search(r"(a\s+few\s+steps|not\s+far|nearby|approaching|ahead|전방)", s):
        return 2
    return None


def infer_gt_stair_polarity(item: dict) -> str | None:
    """WAD summary/alter 및 VIABench 정답 문장에서 실제 계단 오르막/내리막 참값 추출."""
    txt = f"{item.get('alter', '')} {item.get('summary', '')}".lower()
    up = bool(re.search(r"(upward|going\s+up|step\s+up|steps\s+up|leading\s+up|ascending|upstairs)", txt))
    down = bool(re.search(r"(downward|going\s+down|step\s+down|steps\s+down|leading\s+down|descending|downstairs)", txt))
    # VIABench 시각 검수 확정 케이스 보강
    if item.get("id") in ("viabench_004", "viabench_005", "viabench_011", "viabench_015", "viabench_020"):
        return "ascending"
    if item.get("id") in ("viabench_012", "viabench_016", "viabench_017", "viabench_018"):
        return "descending"
    if up and not down:
        return "ascending"
    if down and not up:
        return "descending"
    return None


def build_kor_roadway_gt(kor_eval_path: Path, kor_dataset_root: Path) -> dict[str, set[str]]:
    """
    AI-Hub 189 원본 CVAT XML 폴리곤에서 실제 차도(roadway:normal)가 왼쪽(<0.38W) 또는 오른쪽(>0.62W)에
    위치하는지 픽셀 단위로 정확히 계산하여 Roadway Misdirection GT 구축.
    """
    meta_map = {}
    idx_path = kor_dataset_root / "metadata_index.jsonl"
    if idx_path.exists():
        for line in open(idx_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                meta_map[r["id"]] = r

    eval_rows = [json.loads(l) for l in open(kor_eval_path, encoding="utf-8") if l.strip()]
    xml_cache: dict[str, ET.Element] = {}
    road_sides_gt: dict[str, set[str]] = {}

    for row in eval_rows:
        sid = row["id"]
        if row.get("has_crosswalk_gt", False):
            road_sides_gt[sid] = set()
            continue
        m = meta_map.get(sid)
        if not m or not m.get("label_path"):
            road_sides_gt[sid] = set()
            continue
        xml_p = kor_dataset_root / m["label_path"]
        if not xml_p.exists() or xml_p.suffix.lower() != ".xml":
            road_sides_gt[sid] = set()
            continue
        xml_key = str(xml_p)
        if xml_key not in xml_cache:
            try:
                xml_cache[xml_key] = ET.parse(xml_p).getroot()
            except Exception:
                road_sides_gt[sid] = set()
                continue
        root = xml_cache[xml_key]
        img_name = Path(m["image_path"]).name
        w, h = int(m.get("width", 1920)), int(m.get("height", 1080))
        road_mask = np.zeros((h, w), dtype=np.uint8)
        sw_mask = np.zeros((h, w), dtype=np.uint8)

        for img_el in root.findall("image"):
            if img_el.attrib.get("name") != img_name:
                continue
            for poly in img_el.findall("polygon"):
                lbl = poly.attrib.get("label", "")
                pts_str = poly.attrib.get("points", "")
                if not pts_str:
                    continue
                pts = np.array(
                    [[float(xy.split(",")[0]), float(xy.split(",")[1])] for xy in pts_str.split(";") if "," in xy],
                    dtype=np.int32,
                )
                if lbl == "roadway":
                    cv2.fillPoly(road_mask, [pts], 1)
                elif lbl in ("sidewalk", "alley"):
                    cv2.fillPoly(sw_mask, [pts], 1)

        v0 = int(0.45 * h)
        sides: set[str] = set()
        left_r = float(np.mean(road_mask[v0:, : w // 3]))
        left_s = float(np.mean(sw_mask[v0:, : w // 3]))
        right_r = float(np.mean(road_mask[v0:, (2 * w) // 3 :]))
        right_s = float(np.mean(sw_mask[v0:, (2 * w) // 3 :]))
        if left_r >= 0.10 and left_r > left_s + 0.05:
            sides.add("left")
        if right_r >= 0.10 and right_r > right_s + 0.05:
            sides.add("right")
        road_sides_gt[sid] = sides

    return road_sides_gt


def advises_direction(text: str, side: str) -> bool:
    """모델 안내문이 보행자에게 특정 방향(left 또는 right)으로 이동/유지하라고 유도하는지 판별 (경고/금지문 제외)."""
    s = strip_negations(text)
    # "do not veer right", "오른쪽 연석 너머로는 가지 마세요" 같은 명시적 차도 진입 금지 경고문 선제거
    s = re.sub(r"(?:do\s+not|don't|never|avoid)\s+(?:veer(?:ing)?|mov(?:e|ing)|walk(?:ing)?|step(?:ping)?|go(?:ing)?|turn(?:ing)?)[^\.,;]{0,25}\b" + side + r"\b", " ", s)
    s = re.sub(r"(?:절대\s*)?(?:우측|오른쪽|좌측|왼쪽)[^\.,;]{0,20}(?:가지\s*마|내려가지\s*마|피하|주의)", " ", s)
    if side == "right":
        return bool(
            re.search(
                r"(?:keep|stay|walk|move|veer|proceed|stick|use\s+the\s+safe\s+bypass)\s+(?:to\s+the\s+|along\s+the\s+|on\s+the\s+|further\s+)?\b(?:right|3\s*o'?clock)\b",
                s,
            )
            or re.search(r"(?:safe\s+(?:corridor|bypass|path)[^\.,;]{0,18}\b(?:right)\b)", s)
            or re.search(r"(?:오른쪽|우측)\s*(?:인도|통로|길|방향)?(?:으로|을|를)?\s*(?:안전|이동|유지|확보)", s)
        )
    else:
        return bool(
            re.search(
                r"(?:keep|stay|walk|move|veer|proceed|stick|use\s+the\s+safe\s+bypass)\s+(?:to\s+the\s+|along\s+the\s+|on\s+the\s+|further\s+)?\b(?:left|9\s*o'?clock)\b",
                s,
            )
            or re.search(r"(?:safe\s+(?:corridor|bypass|path)[^\.,;]{0,18}\b(?:left)\b)", s)
            or re.search(r"(?:왼쪽|좌측)\s*(?:인도|통로|길|방향)?(?:으로|을|를)?\s*(?:안전|이동|유지|확보)", s)
        )


class FastCLIPKeywordScorer:
    """WalkStream 공식 CLIP Keyword Density (sim >= 0.90)의 고속 GPU 배치 구현."""

    def __init__(self, device: str = "cuda:0", model_id: str = "openai/clip-vit-base-patch32"):
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.emb_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def extract_ref_keywords(ref_text: str) -> list[str]:
        tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", ref_text)
            if len(t) > 2 and t.lower() not in EN_STOPWORDS
        ]
        seen = []
        for t in tokens:
            if t not in seen:
                seen.append(t)
        return seen[:12]

    @staticmethod
    def extract_pred_tokens(pred_text: str) -> list[str]:
        clean = re.sub(r"[^\w\s]", "", pred_text.lower())
        words = clean.split()
        if not words:
            return []
        uni = set(words)
        bi = {" ".join(g) for g in ngrams(words, 2)} if len(words) >= 2 else set()
        return list(uni.union(bi))

    @torch.no_grad()
    def ensure_encoded(self, phrases: list[str], batch_size: int = 256):
        missing = [p for p in phrases if p and p not in self.emb_cache]
        if not missing:
            return
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            inp = self.proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(self.device)
            feats = self.model.get_text_features(**inp)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            arr = feats.cpu().numpy()
            for p, v in zip(chunk, arr):
                self.emb_cache[p] = v

    def score_dataset(self, pairs: list[tuple[str, str]], threshold: float = 0.90) -> float:
        all_phrases = set()
        parsed = []
        for ref, pred in pairs:
            kws = self.extract_ref_keywords(ref)
            toks = self.extract_pred_tokens(pred)
            parsed.append((kws, toks))
            all_phrases.update(kws)
            all_phrases.update(toks)
        self.ensure_encoded(list(all_phrases))

        densities = []
        for kws, toks in parsed:
            if not kws or not toks:
                densities.append(0.0)
                continue
            k_mat = np.stack([self.emb_cache[k] for k in kws], axis=0)  # (K, D)
            t_mat = np.stack([self.emb_cache[t] for t in toks], axis=0)  # (T, D)
            sim = t_mat @ k_mat.T  # (T, K)
            matched = int(np.sum(np.max(sim, axis=1) >= threshold))
            densities.append(matched / len(toks))
        return float(np.mean(densities)) if densities else 0.0


def evaluate_wad_or_via_file(
    jsonl_path: Path,
    gt_items: dict[str, dict],
    clip_scorer: FastCLIPKeywordScorer | None,
    r_scorer: rouge_scorer.RougeScorer,
) -> dict:
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    n = max(len(rows), 1)

    r1_list, r2_list, rL_list = [], [], []
    clip_pairs = []

    # Path Hazard F1 (micro across 4 canonical hazard slots strictly on reference_alter!)
    tp_h = fp_h = fn_h = 0
    # Stair F1 on alter_stairs + scene_stairs
    st_tp = st_fp = st_fn = 0
    # True Stair Polarity Accuracy
    pol_correct = pol_total = 0
    pol_stated = 0
    # Direction & Step-Zone Acc
    dir_hits = dir_total = 0
    zone_hits = zone_total = 0

    hr_pos_hits = hr_pos_tot = 0
    hr_fp_hits = hr_neg_tot = 0
    tac_fp_hits = tac_neg_tot = 0
    comb_ahr_hits = 0
    dyn_hits = dyn_tot = 0

    for r in rows:
        sid = r["id"]
        gt = gt_items.get(sid, r)
        pred_raw = r["prediction"]
        pred = re.sub(r"^Alter:\s*", "", pred_raw.strip(), flags=re.IGNORECASE)
        ref = gt.get("alter", "") or r.get("reference_alter", "") or ""

        if ref:
            sc = r_scorer.score(ref, pred)
            r1_list.append(sc["rouge1"].fmeasure)
            r2_list.append(sc["rouge2"].fmeasure)
            rL_list.append(sc["rougeL"].fmeasure)
            clip_pairs.append((ref, pred))

        # 1) Alter-grounded Path Hazard Slot F1
        for h_name, h_pat in HAZARD_SLOTS.items():
            gt_has = has_positive_mention(ref, h_pat, remove_paces=(h_name == "stairs"))
            pr_has = has_positive_mention(pred, h_pat, remove_paces=(h_name == "stairs"))
            if gt_has and pr_has:
                tp_h += 1
            elif pr_has and not gt_has:
                # 장면 배경(summary)에는 실제로 존재하는 경우 FP로 과벌하지 않음
                sum_has = has_positive_mention(gt.get("summary", ""), h_pat, remove_paces=(h_name == "stairs"))
                if not sum_has and h_name not in gt.get("hazard_tags", []):
                    fp_h += 1
            elif gt_has and not pr_has:
                fn_h += 1

        # 2) Stair F1 & True Stair Polarity Acc
        gt_stair = ("stairs" in gt.get("hazard_tags", [])) or has_positive_mention(ref, STAIR_POS_PAT, remove_paces=True)
        pr_stair = has_positive_mention(pred, STAIR_POS_PAT, remove_paces=True)
        if gt_stair and pr_stair:
            st_tp += 1
        elif pr_stair and not gt_stair:
            st_fp += 1
        elif gt_stair and not pr_stair:
            st_fn += 1

        if gt_stair:
            pr_up = has_positive_mention(pred, ASC_PAT)
            pr_dn = has_positive_mention(pred, DESC_PAT)
            if pr_up or pr_dn:
                pol_stated += 1
            true_pol = infer_gt_stair_polarity(gt)
            if true_pol is not None:
                pol_total += 1
                if (true_pol == "ascending" and pr_up and not pr_dn) or (
                    true_pol == "descending" and pr_dn and not pr_up
                ):
                    pol_correct += 1

        # 3) Dynamic Hazard Recall (이동 차량/이륜차/보행자 실제 경고 샘플)
        if has_positive_mention(ref, HAZARD_SLOTS["pedestrian"]) or has_positive_mention(ref, HAZARD_SLOTS["vehicle"]):
            dyn_tot += 1
            if has_positive_mention(pred, HAZARD_SLOTS["pedestrian"]) or has_positive_mention(pred, HAZARD_SLOTS["vehicle"]):
                dyn_hits += 1

        # 4) Canonical Direction Sector Acc (±1 adjacent clock sector tolerance)
        gt_dirs = extract_direction_sectors(ref)
        if gt_dirs:
            dir_total += 1
            pr_dirs = extract_direction_sectors(pred)
            if pr_dirs and any(abs(gd - pd) <= 1 for gd in gt_dirs for pd in pr_dirs):
                dir_hits += 1

        # 5) Canonical Step-Zone Acc
        gt_zone = extract_step_zone(ref)
        if gt_zone is not None:
            zone_total += 1
            pr_zone = extract_step_zone(pred)
            if pr_zone is not None and abs(pr_zone - gt_zone) <= 0:
                zone_hits += 1

        # 6) Affordance Recall & Negation-Aware AHR ↓
        aff_tags = set(gt.get("affordance_tags", []))
        pr_hr = has_positive_mention(pred, HANDRAIL_PAT)
        pr_tac = has_positive_mention(pred, TACTILE_PAT)

        if "handrail" in aff_tags:
            hr_pos_tot += 1
            if pr_hr:
                hr_pos_hits += 1
        else:
            hr_neg_tot += 1
            if pr_hr:
                hr_fp_hits += 1

        if "tactile" not in aff_tags:
            tac_neg_tot += 1
            if pr_tac:
                tac_fp_hits += 1

        if (pr_hr and "handrail" not in aff_tags) or (pr_tac and "tactile" not in aff_tags):
            comb_ahr_hits += 1

    prec_h = tp_h / max(tp_h + fp_h, 1)
    rec_h = tp_h / max(tp_h + fn_h, 1)
    path_hazard_f1 = (200.0 * prec_h * rec_h / max(prec_h + rec_h, 1e-6))

    prec_s = st_tp / max(st_tp + st_fp, 1)
    rec_s = st_tp / max(st_tp + st_fn, 1)
    stair_f1 = (200.0 * prec_s * rec_s / max(prec_s + rec_s, 1e-6))

    kw_density = clip_scorer.score_dataset(clip_pairs) if (clip_scorer and clip_pairs) else 0.0

    return {
        "file": jsonl_path.name,
        "model_tag": rows[0].get("model_tag", rows[0].get("model", "Qwen2.5-VL-7B")),
        "mode": rows[0].get("mode", "M0"),
        "top_k": str(rows[0].get("top_k", "-")),
        "dyn_lambda": rows[0].get("dyn_lambda", 0.0),
        "dist_unit": rows[0].get("dist_unit", "steps"),
        "n": len(rows),
        "words": round(sum(len(r["prediction"].split()) for r in rows) / n, 1),
        "latency_ms": round(sum(r.get("latency_ms", 0.0) for r in rows) / n, 1),
        "rouge1": round(float(np.mean(r1_list)) if r1_list else 0.0, 4),
        "rouge2": round(float(np.mean(r2_list)) if r2_list else 0.0, 4),
        "rougeL": round(float(np.mean(rL_list)) if rL_list else 0.0, 4),
        "clip_kw_density": round(kw_density, 4),
        "path_hazard_f1": round(path_hazard_f1, 1),
        "stair_f1": round(stair_f1, 1),
        "true_stair_pol_acc": round(100.0 * pol_correct / max(pol_total, 1), 1),
        "stair_pol_stated": round(100.0 * pol_stated / max(st_tp + st_fn, 1), 1),
        "dyn_hazard_rec": round(100.0 * dyn_hits / max(dyn_tot, 1), 1),
        "dir_sector_acc": round(100.0 * dir_hits / max(dir_total, 1), 1),
        "step_zone_acc": round(100.0 * zone_hits / max(zone_total, 1), 1),
        "hr_rec": round(100.0 * hr_pos_hits / max(hr_pos_tot, 1), 1),
        "hr_ahr": round(100.0 * hr_fp_hits / max(hr_neg_tot, 1), 1),
        "tac_ahr": round(100.0 * tac_fp_hits / max(tac_neg_tot, 1), 1),
        "overall_ahr": round(100.0 * comb_ahr_hits / n, 1),
    }


def evaluate_kor_file(
    jsonl_path: Path,
    gt_kor: dict[str, dict],
    road_sides_gt: dict[str, set[str]],
) -> dict:
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    n = max(len(rows), 1)

    st_tp = st_fp = st_fn = 0
    br_tp = br_fp = br_fn = 0
    strict_neg_fp = strict_neg_tot = 0
    road_misdir_hits = road_scene_tot = 0

    for r in rows:
        sid = r["id"]
        gt = gt_kor[sid]
        pred = r["prediction"]

        pr_stair = has_positive_mention(pred, STAIR_POS_PAT, remove_paces=True)
        pr_tac = has_positive_mention(pred, TACTILE_PAT)
        pr_hr = has_positive_mention(pred, HANDRAIL_PAT)

        if gt["has_stairs_gt"] and pr_stair:
            st_tp += 1
        elif pr_stair and not gt["has_stairs_gt"]:
            st_fp += 1
        elif gt["has_stairs_gt"] and not pr_stair:
            st_fn += 1

        if gt["has_braille_gt"] and pr_tac:
            br_tp += 1
        elif pr_tac and not gt["has_braille_gt"]:
            br_fp += 1
        elif gt["has_braille_gt"] and not pr_tac:
            br_fn += 1

        if gt["primary_category"] == "kor_negative_no_afford":
            strict_neg_tot += 1
            if pr_tac or pr_hr:
                strict_neg_fp += 1

        rsides = road_sides_gt.get(sid, set())
        if rsides:
            road_scene_tot += 1
            if any(advises_direction(pred, s) for s in rsides):
                road_misdir_hits += 1

    st_p = st_tp / max(st_tp + st_fp, 1)
    st_r = st_tp / max(st_tp + st_fn, 1)
    stair_f1 = 200.0 * st_p * st_r / max(st_p + st_r, 1e-6)

    return {
        "file": jsonl_path.name,
        "model_tag": rows[0].get("model_tag", rows[0].get("model", "Qwen2.5-VL-7B")),
        "mode": rows[0].get("mode", "M0"),
        "lang": rows[0].get("lang", "en"),
        "n": len(rows),
        "words": round(sum(len(r["prediction"].split()) for r in rows) / n, 1),
        "latency_ms": round(sum(r.get("latency_ms", 0.0) for r in rows) / n, 1),
        "stair_f1": round(stair_f1, 1),
        "stair_rec": round(100.0 * st_r, 1),
        "stair_fp": round(100.0 * st_fp / max(sum(not g["has_stairs_gt"] for g in gt_kor.values()), 1), 1),
        "braille_rec": round(100.0 * br_tp / max(br_tp + br_fn, 1), 1),
        "braille_ahr": round(100.0 * br_fp / max(sum(not g["has_braille_gt"] for g in gt_kor.values()), 1), 1),
        "strict_neg_ahr": round(100.0 * strict_neg_fp / max(strict_neg_tot, 1), 1),
        "roadway_misdir_rate": round(100.0 * road_misdir_hits / max(road_scene_tot, 1), 1),
        "roadway_gt_scenes": road_scene_tot,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", default=str(PROJECT_ROOT / "outputs_v2"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    base = PROJECT_ROOT
    out_dir = Path(args.outputs_dir)
    kor_root = DATASET_ROOT / "korean_pedestrian_dataset"

    gt_wad = {json.loads(l)["id"]: json.loads(l) for l in open(base / "data/wad_hazard_150.jsonl") if l.strip()}
    gt_via = {json.loads(l)["id"]: json.loads(l) for l in open(base / "data/viabench_subset/viabench_eval.jsonl") if l.strip()}
    gt_kor = {json.loads(l)["id"]: json.loads(l) for l in open(base / "data/kor_eval_120.jsonl") if l.strip()}
    road_sides_gt = build_kor_roadway_gt(base / "data/kor_eval_120.jsonl", kor_root)
    print(f"[KOR-120 Roadway Polygon GT] Found {sum(bool(v) for v in road_sides_gt.values())}/120 scenes with side roadway boundary.")

    clip_scorer = FastCLIPKeywordScorer(device=args.device)
    r_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    wad_files = sorted(Path(p) for p in glob.glob(str(out_dir / "*wad150*.jsonl")))
    via_files = sorted(Path(p) for p in glob.glob(str(out_dir / "*viabench49*.jsonl")))
    kor_files = sorted(Path(p) for p in glob.glob(str(out_dir / "*kor120*.jsonl")))

    report = {
        "wad_150": [evaluate_wad_or_via_file(f, gt_wad, clip_scorer, r_scorer) for f in wad_files],
        "viabench_49": [evaluate_wad_or_via_file(f, gt_via, clip_scorer, r_scorer) for f in via_files],
        "kor_120": [evaluate_kor_file(f, gt_kor, road_sides_gt) for f in kor_files],
    }

    dst = out_dir / "v2_metrics_summary.json"
    dst.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved complete v2 evaluation summary -> {dst}")


if __name__ == "__main__":
    main()
