#!/usr/bin/env python3
"""
[핵심 모듈 3 — v2] 3D 보행 통로 게이트(Ego-Corridor Gate) + 개인화 보폭 기반 정적/동적 통합 긴급도 수식(U_i)
+ Top-K(1, 2, 3, All) 페어링 + Abstention Guardrail.

v2 핵심 수식:
    U_i(λ) = w_type(i) * γ_path(X_i, motion_i) * [ max(0.25, cos θ_i)/(N_steps_i + 0.5) + λ * (v_rad + 1.2 * v_lat)/(d_i + 0.1) ]
여기서 γ_path는 직진 보행 통로(|X_i| <= 1.25m) 밖의 옆 건물 현관 계단 등 비경로 정적 구조물의 과잉 경고를 억제함.
"""
from __future__ import annotations

import math

# 위험 유형 가중치 w_type. 목록에 없는 유형은 1.0.
RISK_WEIGHTS = {
    "stairs": 2.30,
    "curb": 1.65,
    "ramp": 1.45,
    "vehicle": 1.55,
    "bicycle": 1.40,
    "bollard": 1.35,
    "pole": 1.25,
    "barrier": 1.25,
    "crosswalk": 1.20,
    "obstacle": 1.20,
    "pedestrian": 1.25,
}


def compute_path_gate(obj: dict) -> float:
    """
    [v2 Ego-Corridor Gate]:
    접근/횡단 이동체가 아닌 순수 정적 객체가 내 직진 보행 통로 폭(|X| <= 1.25m) 밖에 치우쳐 있으면
    (예: wad_test_0078의 우측 건물 현관 계단) 위험도를 감쇠하여 실제 정면 경로 위험이 우선 선택되도록 함.

    Returns:
        γ_path. 접근/횡단 중이거나 (|X| <= 1.25m 이고 |θ| <= 20°) 이면 1.0,
        |X| <= 1.75m 이면 0.60, 그 밖은 0.32.
    """
    motion = obj.get("motion") or {}
    v_rad = float(motion.get("v_rad_mps", 0.0))
    v_lat = float(motion.get("v_lat_mps", 0.0))
    m_state = str(motion.get("motion_state", "static"))

    # 접근/횡단 중인 동적 객체는 측면에서 달려와도 충돌 위험이 크므로 감쇠하지 않음
    if v_rad >= 0.25 or v_lat >= 0.20 or "approaching" in m_state or "crossing" in m_state:
        return 1.0

    lat_x = abs(float(obj.get("lateral_x_m", 0.0)))
    theta_deg = abs(math.degrees(float(obj.get("theta_rad", 0.0))))

    if lat_x <= 1.25 and theta_deg <= 20.0:
        return 1.0
    if lat_x <= 1.75:
        return 0.60
    return 0.32


def compute_urgency(
    obj: dict, dyn_lambda: float = 0.0, lat_beta: float = 1.2, *, use_path_gate: bool = True,
) -> float:
    """
    dyn_lambda = 0.0: 단일 프레임 정적 위험도 (공정 비교용 Ours-Static)
    dyn_lambda > 0.0: 머리 흔들림 보정 접근/횡단 속도(Inverse-TTC) 반영 (Ours-Dynamic)

    U_i = w_type * γ_path * [ max(0.25, cos θ)/(steps + 0.5) + λ * 1.6 * (v_rad + β * v_lat)/(d + 0.1) ]

    Args:
        obj: 장면 객체 딕셔너리 (``type``, ``dist_m``, ``steps``, ``theta_rad``, ``motion`` 등).
        dyn_lambda: 동적 항 가중치 λ.
        lat_beta: 횡단 속도 가중치 β.
        use_path_gate: False 면 γ_path=1 (no_path_gate ablation).

    Returns:
        소수 4자리로 반올림한 긴급도 U_i.
    """
    w = RISK_WEIGHTS.get(obj["type"], 1.0)
    theta = float(obj.get("theta_rad", 0.0))
    cos_t = max(0.25, math.cos(theta))
    d = max(0.1, float(obj["dist_m"]))
    steps = float(obj.get("steps", max(1, round(d / 0.64))))
    gamma_path = compute_path_gate(obj) if use_path_gate else 1.0

    static_term = cos_t / (steps + 0.5)
    dyn_term = 0.0
    if dyn_lambda > 0.0 and obj.get("motion"):
        v_rad = max(0.0, float(obj["motion"].get("v_rad_mps", 0.0)))
        v_lat = max(0.0, float(obj["motion"].get("v_lat_mps", 0.0)))
        dyn_term = float(dyn_lambda) * 1.6 * (v_rad + lat_beta * v_lat) / (d + 0.1)

    return round(w * gamma_path * (static_term + dyn_term), 4)


def select_top_k_scene(
    scene: dict,
    top_k: int | str = 2,
    dyn_lambda: float = 0.0,
    max_static_steps: int = 10,
    *, use_path_gate: bool = True,
) -> dict:
    """
    물리 검증을 통과한 객체들 중에서:
    1) 너무 먼 정적 배경 객체(>10 steps, 단 정면 계단/횡단보도는 12 steps까지 허용) 제외
    2) Urgency U_i 상위 Top-K 위험(Hazards) 선택 (ID: H1, H2, ...)
    3) 보폭순 상위 Top-K 안전 어포던스(Affordances) 선택 (ID: A1, A2, ...)
    4) 검증된 어포던스가 0개이면 Abstention Guardrail("NONE") 발동!

    위험 선택 시 K 가 유한하면 서로 다른 유형을 먼저 하나씩 채운 뒤 같은 유형의 나머지로 채운다.
    선택된 객체 딕셔너리는 원본의 사본이며 ``tag_id`` (H1.. / A1..), ``urgency``, ``path_gate`` 가 추가된다.

    Args:
        scene: ``PerceptionPipeline.process_image`` 결과 (또는 캐싱된 장면 JSON).
        top_k: 1, 2, 3 또는 "all".
        dyn_lambda: 긴급도 동적 항 가중치 λ.
        max_static_steps: 정적 위험의 최대 걸음 수 (계단·횡단보도는 12).
        use_path_gate: 경로 게이트 사용 여부.

    Returns:
        ``selected_hazards``, ``selected_affordances``, ``abstention_guardrail`` (bool),
        ``safe_corridor``, ``ground_calibration``, ``top_k``, ``dyn_lambda``.
    """
    k_val = 999 if str(top_k).lower() == "all" else int(top_k)

    valid_objs = [o for o in scene.get("objects", []) if o.get("is_physically_valid", False)]
    hazards = []
    for o in valid_objs:
        if o["role"] != "hazard":
            continue
        steps = int(o.get("steps", 5))
        m_state = str((o.get("motion") or {}).get("motion_state", "static"))
        is_approaching = "approaching" in m_state or "crossing" in m_state
        step_cap = 12 if o["type"] in ("stairs", "crosswalk") else max_static_steps
        if not is_approaching and steps > step_cap:
            continue
        hazards.append(dict(o))

    affordances = [dict(o) for o in valid_objs if o["role"] == "affordance" and int(o.get("steps", 5)) <= 11]

    for h in hazards:
        h["path_gate"] = round(compute_path_gate(h), 2) if use_path_gate else 1.0
        h["urgency"] = compute_urgency(h, dyn_lambda=dyn_lambda, use_path_gate=use_path_gate)
    hazards.sort(key=lambda x: x["urgency"], reverse=True)

    if k_val < 999:
        primary_by_type = []
        overflow = []
        seen_types = set()
        for h in hazards:
            if h["type"] not in seen_types:
                seen_types.add(h["type"])
                primary_by_type.append(h)
            else:
                overflow.append(h)
        selected_hazards = (primary_by_type + overflow)[:k_val]
    else:
        selected_hazards = hazards[:k_val]

    for i, h in enumerate(selected_hazards, start=1):
        h["tag_id"] = f"H{i}"

    affordances.sort(key=lambda x: x.get("steps", x["dist_m"]))
    selected_affs = affordances[:k_val]
    for i, a in enumerate(selected_affs, start=1):
        a["tag_id"] = f"A{i}"

    abstention_active = len(selected_affs) == 0

    return {
        "top_k": top_k,
        "dyn_lambda": dyn_lambda,
        "selected_hazards": selected_hazards,
        "selected_affordances": selected_affs,
        "abstention_guardrail": abstention_active,
        "safe_corridor": scene.get("safe_corridor", {}),
        "ground_calibration": scene.get("ground_calibration", {}),
    }
