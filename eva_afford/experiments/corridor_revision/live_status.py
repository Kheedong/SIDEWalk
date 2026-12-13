"""Read the experiment's durable outputs and show live progress in one terminal."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import re
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parent
PAPER = RUN.parents[1]/"paper_short_kr"
FAMILIES = ("qwen25vl7b","internvl35_8b","llava_ov_7b")
VARIANTS = ("no_step_fields","no_corridor_slot","coarse_cues","nearest_hazards","no_path_gate")


def line_count(path):
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return sum(1 for _ in f)


def latest_line(path, pattern):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-32000))
        lines=f.read().decode(errors="replace").splitlines()
    return next((s for s in reversed(lines) if re.search(pattern,s)), "")


def status():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    paths = list((RUN/"outputs").glob("*.jsonl"))
    native = [p for p in paths if re.search(r"_m[13]_",p.name)]
    lists = [p for p in paths if "_m_naive_" in p.name]
    parts = [p for p in paths if any("_"+v+"_" in p.name for v in VARIANTS)]
    journals = {family:line_count(RUN/f"{family}_generations.jsonl") for family in FAMILIES}
    controls = [json.loads(s)["match"] for p in RUN.glob("*_repeat_controls.jsonl") for s in p.read_text().splitlines() if s]
    main_modes = (("wad150","10"),("viabench49","05"),("kor120_en","0"))
    main_count = sum((RUN/"outputs"/f"{fam}_m3_full_k2_lam{lam}_steps_{ds}.jsonl").exists()
                     for fam in FAMILIES for ds,lam in main_modes)
    try:
        gpu = subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=memory.used,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"],text=True,timeout=4).strip().split(", ")
        mem = f"GPU 3 RTX A6000  |  사용 {int(gpu[0])/1024:.1f} GiB  여유 {int(gpu[1])/1024:.1f} GiB  사용률 {gpu[2]}%"
    except (OSError, ValueError, subprocess.SubprocessError):
        mem = "GPU 3 상태 조회 대기"
    val=(RUN/"run_validation.json").is_file()
    timed=(RUN/"latency_summary.json").is_file()
    paper=(PAPER/"sidewalk_corridor_revision_source.zip").is_file()
    lines=["SIDEWalk 실험 현황",now+"   (10초마다 갱신)","",mem,
           f"결과 파일  {len(paths)}/41  |  완료 파일에 저장된 조건별 출력  {sum(line_count(p) for p in paths)}/4608",
           f"주 비교 Full  {main_count}/9  |  추가 단순 목록 {len(lists)}/7  |  기존 통로 사용 조건 재평가 {len(native)}/19",
           f"Qwen 입력 비교  {len(parts)}/15  |  재생성 대조  {sum(controls)}/{len(controls)} 일치 (목표 9)",
           f"실제 신규 생성 저널  {sum(journals.values())}건  (반복 대조 별도)",""]
    for label in ["qwen","llava","internvl"]:
        logs=sorted(RUN.glob(label+"*.log"),key=lambda p:p.stat().st_mtime,reverse=True)
        text=next((s for p in logs if (s:=latest_line(p,r'\.jsonl [0-9]+ /|Saved .+\.jsonl'))),"")
        if text.startswith("Saved "):
            text="저장 완료  "+Path(text[6:]).name
        lines.append(label+" 최근 기록  "+text)
    lines.extend(["", "전체 파일·ID 검증  "+("완료" if val else "대기"),
                  "독립 지연 측정  "+("완료" if timed else (latest_line(RUN/"latency.log",r"Measured [0-9]+/30|Warmup complete") or "대기")),
                  "수정 원고·소스 패키지  "+("완료" if paper else "작성 중"),
                  "복구 기록  06:48 UTC SIGTERM → 06:49 재시작. 저장된 983건 재사용."])
    return lines, val and timed and paper


def main():
    while True:
        lines, finished = status()
        tmp=RUN/"live_status.tmp"
        tmp.write_text("# SIDEWalk 실험 현황\n\n```text\n"+"\n".join(lines[1:])+"\n```\n")
        tmp.replace(RUN/"live_status.md")
        if sys.stdout.isatty():
            print("\033[2J\033[H",end="")
        print("\n".join(lines),flush=True)
        if finished or "--once" in sys.argv:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
