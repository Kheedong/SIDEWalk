"""
EVA / SIDEWalk: 1인칭 보행 영상용 위험·시각 보조 단서 접지(grounding) 패키지.

고정된(frozen) MLLM이 시각장애인 보행자에게 1~2문장의 즉각적인 안내문을 생성할 때,
(1) 경로 위험(hazard)과 (2) 시각 보조 단서(affordance: 손잡이·점자블록)를 서로 다른
입력 채널로 나눠 전달한다. 단서 채널이 비어 있으면 단서 언급을 보류(abstain)하도록 지시한다.

처리 단계와 모듈 대응
---------------------
1. 인식 (``perception``)
   GroundingDINO 탐지 → SAM 마스크 → Depth Anything V2 메트릭 깊이,
   차도/인도 문맥 마스크, 점자블록 색·질감 검출, 물리 정합성 필터.
2. 3D 기하 (``geometry_3d``)
   깊이 역투영, RANSAC 지면 평면 보정, 카메라 높이 기반 걸음 수 환산,
   계단 상행/하행 추정, 차도를 배제한 안전 통로(좌·중앙·우) 선택.
3. 움직임 (``motion_ttc``)
   직전 프레임과의 호모그래피로 머리 흔들림을 보정한 뒤
   동적 객체의 접근(v_rad)·횡단(v_lat) 속도를 추정.
4. 선택 (``pairing``)
   긴급도 U_i 로 위험 상위 K개, 거리순으로 단서 상위 K개를 고르고
   단서가 0개이면 abstention guardrail 을 켠다.
5. 입력 구성 (``prompt_builder``, ``som_renderer``)
   Ablation 모드(M0 ~ M3_full)에 따라 JSON 슬롯 프롬프트와
   Set-of-Mark 오버레이 영상(위험 빨강 [H*], 단서 초록 [A*])을 만든다.

일반적인 사용 흐름::

    from eva.perception import PerceptionPipeline
    from eva.pairing import select_top_k_scene
    from eva.prompt_builder import build_vlm_prompt, use_visual_som
    from eva.som_renderer import render_som_overlay

    pipe = PerceptionPipeline(device="cuda:0", mount="head")
    scene = pipe.process_image("frame.jpg", prev_image_path="prev.jpg")
    paired = select_top_k_scene(scene, top_k=2, dyn_lambda=0.0)
    prompt = build_vlm_prompt("M3_full", scene, paired, lang="en")
    if use_visual_som("M3_full"):
        render_som_overlay("frame.jpg", paired, out_path="frame_som.jpg")
    # prompt 와 (SoM) 영상을 임의의 MLLM 에 입력한다.
"""
