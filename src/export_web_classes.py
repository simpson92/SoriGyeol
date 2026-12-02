"""configs/classes.yaml + configs/yamnet_map.yaml → web/classes.json

웹 앱(브라우저)은 YAML을 읽지 못하므로 웹에 필요한 것만 JSON 하나로 내보낸다.
  - classes.yaml   → 클래스의 id·이름·우선순위·사용 여부 (+ 있으면 threshold)
  - yamnet_map.yaml → 클래스마다 묶을 YAMNet 라벨 (yamnet_labels)
  - calibration.json → (있으면) 클래스마다 점수 → 확률 변환표 (calibration, docs/calibration-format.md)

둘 중 하나라도 고친 뒤에는 이 스크립트를 실행하고, web/classes.json을 같은 PR에 넣는다.

실행 (레포 맨 위에서):
    python src/export_web_classes.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("pyyaml이 필요해요. 먼저 실행하세요: uv pip install pyyaml")

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ROOT / "configs" / "classes.yaml"
YAMNET_MAP = ROOT / "configs" / "yamnet_map.yaml"
CALIBRATION = ROOT / "configs" / "calibration.json"  # 없으면 변환표 없이 내보냄
DST = ROOT / "web" / "classes.json"

KEYS = ("id", "name_ko", "priority", "enabled")
OPTIONAL_KEYS = ("threshold",)  # 있으면 같이 내보냄 (YAMNet 평가로 정한 클래스별 기준 점수)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_calibration(class_ids: set) -> dict:
    """configs/calibration.json → {id: {score, method, levels, x, y}}. 파일이 없으면 빈 dict.

    형식 규칙(docs/calibration-format.md)을 어기면 웹이 잘못된 확률을 보여 주므로 여기서 멈춘다.
    """
    if not CALIBRATION.exists():
        return {}
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if cal.get("version") != 1:
        sys.exit(f"calibration.json version이 1이 아니에요: {cal.get('version')}")
    for key in ("score", "levels", "classes"):
        if key not in cal:
            sys.exit(f"calibration.json에 '{key}'가 없어요.")

    out = {}
    for cid, pts in cal["classes"].items():
        x, y = pts.get("x", []), pts.get("y", [])
        where = f"calibration.json의 '{cid}'"
        if cid not in class_ids:
            sys.exit(f"{where}: classes.yaml에 없는 id예요.")
        if not x or len(x) != len(y):
            sys.exit(f"{where}: x와 y 길이가 달라요 ({len(x)} · {len(y)}).")
        if any(b < a for a, b in zip(x, x[1:])):
            sys.exit(f"{where}: x가 커지는 순서가 아니에요.")
        if any(b < a for a, b in zip(y, y[1:])) or not all(0 <= v <= 1 for v in y):
            sys.exit(f"{where}: y는 0~1이고 줄어들면 안 돼요.")
        out[cid] = {"score": cal["score"], "method": cal.get("method"), "levels": cal["levels"], "x": x, "y": y}
    return out


def main() -> None:
    cfg = load_yaml(CLASSES)
    mapping = load_yaml(YAMNET_MAP).get("mapping", {})

    # 같은 YAMNet 라벨이 두 클래스에 들어 있으면 점수가 양쪽에 겹쳐 잡히므로 막는다
    dup = [label for label, n in Counter(l for ls in mapping.values() for l in ls).items() if n > 1]
    if dup:
        sys.exit(f"yamnet_map.yaml에서 두 클래스에 같이 들어간 라벨이 있어요: {dup}")

    known_ids = {c["id"] for c in cfg["classes"]} | {c["id"] for c in cfg.get("candidates", [])}
    unknown = sorted(set(mapping) - known_ids)
    if unknown:
        print(f"[주의] yamnet_map.yaml에 classes.yaml에 없는 id가 있어요: {unknown}")

    calibration = load_calibration({c["id"] for c in cfg["classes"]})

    classes = []
    for c in cfg["classes"]:
        missing = [k for k in KEYS if k not in c]
        if missing:
            sys.exit(f"classes.yaml의 '{c.get('id', '?')}' 항목에 {missing}가 없어요.")
        item = {k: c[k] for k in KEYS}
        item.update({k: c[k] for k in OPTIONAL_KEYS if k in c})
        item["yamnet_labels"] = mapping.get(c["id"], [])
        if c["id"] in calibration:
            item["calibration"] = calibration[c["id"]]
        classes.append(item)

    # 알림 대상인데 연결된 YAMNet 라벨이 없으면 웹에서 절대 감지되지 않으므로 알려 준다
    no_labels = [c["id"] for c in classes if c["enabled"] and c["priority"] > 0 and not c["yamnet_labels"]]
    if no_labels:
        print(f"[주의] 알림 대상인데 yamnet_map.yaml에 라벨이 없는 클래스: {no_labels}")

    out = {
        "_note": "자동 생성 파일. 직접 고치지 말고 configs/classes.yaml · configs/yamnet_map.yaml · "
                 "configs/calibration.json을 고친 뒤 "
                 "src/export_web_classes.py를 실행하세요.",
        "version": cfg.get("version"),
        "classes": classes,
    }
    DST.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    alerts = [c["name_ko"] for c in classes if c["enabled"] and c["priority"] > 0 and c["yamnet_labels"]]
    cal_ids = [c["id"] for c in classes if "calibration" in c]
    cal_text = f"변환표: {', '.join(cal_ids)} ({next(iter(calibration.values()))['score']})" if cal_ids else "변환표 없음"
    print(f"{DST.relative_to(ROOT)} 저장 완료 · 클래스 {len(classes)}개 · 알림 대상: {', '.join(alerts) or '없음'} · {cal_text}")


if __name__ == "__main__":
    main()