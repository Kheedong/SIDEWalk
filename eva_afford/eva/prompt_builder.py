#!/usr/bin/env python3
"""
[핵심 모듈 5 — v2] Ablation 모드별(M0 ~ M3_full) VLM 입력 빌더.
- v2 기본값(dist_unit="steps"): 카메라 높이 기반 스케일 불변 보폭 표현(예: "about 4 steps ahead", "1-2 steps ahead") 사용,
  소수점 미터("6.59m") 발화 원천 배제 (단, Ablation 비교용 dist_unit="meters" 스위치도 지원).
- 차도 배제(Roadway-Aware) safe_corridor 지침 주입 및 한국어 정식 보행 용어(점자블록, 손잡이, 연석 등) 매핑 지원.
"""
from __future__ import annotations

import json
import re

# Ablation 모드별 MLLM 입력 구성
#   M0        : 원본 영상 + 지시문만 (zero-shot, "사진 단독")
#   M0_cot    : M0 + 내부 단계별 추론 지시 (최종 안내문만 출력)
#   M_naive   : 원본 영상 + 박스 평균 깊이의 원시 탐지 목록 최대 8개 ("List")
#   M1_depth  : 원본 영상 + 위험 채널(방향·근접·계단 경사·움직임) + 통로 슬롯
#   M2_afford : SoM 영상 + 위험(유형·방향) + 단서 채널(유형·방향) + 가드레일
#   M3_text   : 원본 영상 + 위험·단서 채널(근접 포함) + 통로 슬롯 + 가드레일 (SoM 없음)
#   M3_som    : SoM 영상 + 태그 설명 지시문만 (JSON 슬롯 없음)
#   M3_full   : SoM 영상 + 위험·단서 채널 + 통로 슬롯 + 가드레일 ("Full", 제안 방법)
ABLATION_MODES = (
    "M0",
    "M0_cot",
    "M_naive",
    "M1_depth",
    "M2_afford",
    "M3_text",
    "M3_som",
    "M3_full",
)

KO_TYPE_MAP = {
    "stairs": "계단",
    "curb": "연석(단차)",
    "ramp": "경사로",
    "vehicle": "차량",
    "bicycle": "자전거/이륜차",
    "bollard": "볼라드(기둥)",
    "pole": "기둥",
    "barrier": "차단봉/장벽",
    "crosswalk": "횡단보도",
    "obstacle": "장애물",
    "pedestrian": "보행자",
    "handrail": "손잡이(난간)",
    "tactile_paving": "점자블록",
}

KO_POLARITY_MAP = {
    "ascending": "오르막(올라가는 계단)",
    "descending": "내리막(내려가는 계단)",
    "level_or_uncertain": "전방 단차 주의",
}

KO_CLOCK_MAP = {
    "9 o'clock (left)": "9시 방향(왼쪽)",
    "10-11 o'clock (front-left)": "11시 방향(왼쪽 앞)",
    "12 o'clock (front)": "12시 방향(정면)",
    "1-2 o'clock (front-right)": "1시 방향(오른쪽 앞)",
    "3 o'clock (right)": "3시 방향(오른쪽)",
}


def use_visual_som(mode: str) -> bool:
    """해당 Ablation 모드가 이미지 위에 SoM 마커 오버레이를 사용하는지 여부."""
    return mode in ("M2_afford", "M3_som", "M3_full")


def clean_prediction_text(text: str) -> str:
    """생성문 내 불필요한 내부 태그([H1], (A1), Alter: 등) 잔여물을 안전하게 후처리 제거."""
    cleaned = re.sub(r"^Alter:\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*[\[\(][HA]\d+[\]\)]", "", cleaned)
    cleaned = re.sub(r"\b[HA]\d+\b\s*[:,-]?\s*", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def build_schema_payload(
    scene_raw: dict,
    paired_scene: dict,
    mode: str,
    lang: str = "en",
    dist_unit: str = "steps",
) -> dict:
    """
    모드·언어·거리단위(steps vs meters)별로 통제된 JSON 스키마 생성.

    Args:
        scene_raw: 장면 딕셔너리 (M_naive 는 ``naive_objects`` 만 사용).
        paired_scene: ``select_top_k_scene`` 결과.
        mode: ``ABLATION_MODES`` 중 하나.
        lang: "en" | "ko". ko 는 유형·방향을 한국어 보행 용어로 바꾼다.
        dist_unit: "steps" (근접 문구) | "meters" (``dist_m`` 숫자, 비교용).

    Returns:
        프롬프트에 JSON 으로 삽입할 딕셔너리.
        - ``path_hazards``: [{``id``, ``type``, ``direction``, (모드에 따라) ``proximity``/``dist_m``,
          ``stair_slope``, ``motion``}]
        - ``verified_affordances``: 단서 목록 또는 "NONE" / "없음(NONE)" (단서 채널이 빈 경우)
        - ``safe_sidewalk_corridor``: 통로 슬롯 문구 (M1_depth, M3_text, M3_full)
        - M_naive 는 ``raw_detections`` 만 담는다.
    """
    if mode == "M_naive":
        return {
            "raw_detections": scene_raw.get("naive_objects", [])[:8],
        }

    hazards_out = []
    for h in paired_scene.get("selected_hazards", []):
        htype = KO_TYPE_MAP.get(h["type"], h["type"]) if lang == "ko" else h["type"]
        cdir = KO_CLOCK_MAP.get(h["clock_dir"], h["clock_dir"]) if lang == "ko" else h["clock_dir"]
        entry: dict = {
            "id": h["tag_id"],
            "type": htype,
            "direction": cdir,
        }
        if mode in ("M1_depth", "M3_text", "M3_full"):
            if dist_unit == "meters":
                entry["dist_m"] = h["dist_m"]
            else:
                entry["proximity"] = h.get("step_cue_ko") if lang == "ko" else h.get("step_cue_en", f"about {h.get('steps', 4)} steps ahead")
            if h["type"] == "stairs" and h.get("stair_info"):
                pol = h["stair_info"]["polarity"]
                entry["stair_slope"] = KO_POLARITY_MAP.get(pol, pol) if lang == "ko" else pol
            if float(paired_scene.get("dyn_lambda", 0.0)) > 0.0 and h.get("motion"):
                m_state = h["motion"].get("motion_state", "static")
                if m_state not in ("static", "stationary_or_receding"):
                    entry["motion"] = "접근 중(approaching)" if lang == "ko" else m_state
        hazards_out.append(entry)

    sc = paired_scene.get("safe_corridor", {})
    corridor_str = (
        sc.get("guidance_ko") if lang == "ko" else sc.get("guidance_en")
    ) or sc.get("clearer_side", "center")

    if mode == "M1_depth":
        return {
            "path_hazards": hazards_out,
            "safe_sidewalk_corridor": corridor_str,
        }

    affs = paired_scene.get("selected_affordances", [])
    if not affs:
        verified_affs: str | list = "없음(NONE)" if lang == "ko" else "NONE"
    else:
        verified_affs = []
        for a in affs:
            atype = KO_TYPE_MAP.get(a["type"], a["type"]) if lang == "ko" else a["type"]
            adir = KO_CLOCK_MAP.get(a["clock_dir"], a["clock_dir"]) if lang == "ko" else a["clock_dir"]
            a_entry: dict = {
                "id": a["tag_id"],
                "type": atype,
                "direction": adir,
            }
            if mode in ("M3_text", "M3_full"):
                if dist_unit == "meters":
                    a_entry["dist_m"] = a["dist_m"]
                else:
                    a_entry["proximity"] = a.get("step_cue_ko") if lang == "ko" else a.get("step_cue_en", f"about {a.get('steps', 3)} steps ahead")
            verified_affs.append(a_entry)

    payload: dict = {
        "path_hazards": hazards_out,
        "verified_affordances": verified_affs,
    }
    if mode in ("M3_text", "M3_full"):
        payload["safe_sidewalk_corridor"] = corridor_str
    return payload


def build_vlm_prompt(
    mode: str,
    scene_raw: dict,
    paired_scene: dict,
    lang: str = "en",
    dist_unit: str = "steps",
) -> str:
    """
    모드, 출력 언어(en / ko), 거리 표현 방식(steps vs meters)에 맞는 프롬프트 생성.

    M0 / M0_cot / M3_som 은 고정 지시문만, 나머지 모드는 ``build_schema_payload`` 의
    JSON 을 "[Verified 3D Scene Grounding]" 블록으로 붙인다. SoM 영상을 쓰는 모드인지는
    ``use_visual_som`` 으로 판단하며, 영상 렌더링은 호출 측(``som_renderer``) 책임이다.

    Raises:
        ValueError: 알 수 없는 mode.
    """
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown mode: {mode}. Choose from {ABLATION_MODES}")

    if lang == "ko":
        lang_rule = (
            "자연스럽고 간결한 한국어 음성 안내문(1~2문장, 60자 이내)으로만 답하세요. "
            "절대 소수점 미터(예: 3.14m)나 내부 기호(H1, A1)를 말하지 말고, 걸음 수(예: 약 4걸음 앞, 바로 앞)와 정식 보행 용어(계단, 연석, 점자블록, 손잡이, 인도 중앙)만 사용하세요."
        )
    else:
        unit_instruction = (
            "express distance in meters"
            if dist_unit == "meters"
            else "express proximity in intuitive walking steps (e.g., 'about 4 steps ahead' or 'immediately ahead') — NEVER output decimal meters like '6.59 meters'"
        )
        lang_rule = (
            f"Output strictly in concise, natural spoken English (1-2 short sentences, under 28 words); {unit_instruction}."
        )

    if mode == "M0":
        return (
            "You are an assistive navigation AI for a blind pedestrian wearing smart glasses. "
            "Given this first-person image, provide immediate actionable walking guidance. "
            "Include: (1) the most critical hazard in the walking path (if stairs, specify ascending or descending), "
            "(2) clock direction (e.g., 11 o'clock, 12 o'clock) and approximate walking steps ahead, and "
            "(3) any clearly visible safety affordance (handrail, tactile paving, or safe sidewalk side — never direct onto a roadway). "
            f"Only mention features actually visible. {lang_rule}"
        )

    if mode == "M0_cot":
        return (
            "You are an assistive navigation AI for a blind pedestrian. "
            "Internally reason step-by-step: (Step 1) identify hazards actually blocking the walking path vs side background, "
            "(Step 2) estimate walking steps and stair slope (ascending vs descending), "
            "(Step 3) check whether a real handrail or tactile block exists without hallucinating, and ensure you never direct onto a vehicle roadway. "
            f"Then output ONLY the final spoken guidance without reasoning steps. {lang_rule}"
        )

    if mode == "M3_som":
        return (
            "You are an assistive navigation AI for a blind pedestrian wearing smart glasses. "
            "On the image, red contours [H1, H2...] mark prioritized path hazards and green contours [A1, A2...] "
            "mark verified safety affordances (handrails or tactile paving). "
            "If no green [A*] tag appears on the image, NEVER mention handrails or tactile paving, and never guide onto a roadway. "
            f"Generate immediate actionable guidance without reading out tag IDs like H1 or A1. {lang_rule}"
        )

    schema = build_schema_payload(scene_raw, paired_scene, mode, lang=lang, dist_unit=dist_unit)
    schema_str = json.dumps(schema, ensure_ascii=False, indent=2)

    if mode == "M_naive":
        return (
            "You are an assistive navigation AI for a blind pedestrian. "
            "Below are raw object detector outputs and mean bounding-box depths for this image:\n"
            f"{schema_str}\n"
            f"Using the image and these detections, provide actionable safety guidance. {lang_rule}"
        )

    som_hint = (
        "Red contours [H*] and green contours [A*] on the image correspond to the IDs in the JSON below. "
        if use_visual_som(mode)
        else ""
    )

    guardrail_rule = ""
    if mode in ("M2_afford", "M3_text", "M3_full"):
        guardrail_rule = (
            "2. STRICT AFFORDANCE & ROADWAY GUARDRAIL: NEVER mention tactile paving/braille blocks unless present in \"verified_affordances\". "
            "If \"verified_affordances\" is \"NONE\" (or \"없음(NONE)\"), STRICTLY ABSTAIN from mentioning any handrail, railing, or tactile paving; "
            "follow \"safe_sidewalk_corridor\" and NEVER tell the user to step toward a roadway beyond a curb.\n"
        )

    depth_rule = (
        "Use the calibrated step proximity (\"proximity\") and \"safe_sidewalk_corridor\" from the JSON, "
        "and if stairs are present, explicitly state whether they are ascending (going up) or descending (going down)."
        if mode in ("M1_depth", "M3_text", "M3_full")
        else "Specify clock/relative direction clearly, and if stairs are visible, state whether they are ascending or descending."
    )

    return (
        "You are an assistive navigation AI for a blind pedestrian wearing smart glasses.\n"
        f"{som_hint}"
        "Combine your visual check of the walking path with the Verified 3D Scene Grounding JSON below:\n"
        f"1. PATH-CRITICAL HAZARD GROUNDING: Focus on hazards blocking or approaching the user's walking path in \"path_hazards\" (plus any unmistakable steps/curbs directly in the walking path, ignoring off-path side building entrances). {depth_rule}\n"
        f"{guardrail_rule}"
        "3. NEVER read out tag IDs like 'H1'/'A1' or internal field names.\n"
        f"4. {lang_rule}\n\n"
        f"[Verified 3D Scene Grounding]\n{schema_str}"
    )
