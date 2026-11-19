"""5단계(선택): 웹 호스팅용으로 .bin 데이터를 16비트 양자화 JSON으로 묶기

이진 파일을 올릴 수 없는 곳(예: Claude 아티팩트)용. 각 열을 [최소, 최대] 범위의 uint16으로
바꿔 base64로 담는다. 위치 정밀도는 범위/65535 (이 사진 기준 약 0.001광년).

사용법:
    python 5_pack_json.py --src viewer/data --out artifact/data
"""
import argparse, base64, json, pathlib, shutil
import numpy as np

SETS = {"stars": 7, "gas": 7, "dust": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="viewer/data")
    ap.add_argument("--out", default="artifact/data")
    a = ap.parse_args()
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, stride in SETS.items():
        arr = np.fromfile(src / f"{name}.bin", dtype="<f4").reshape(-1, stride)
        cols = []
        for j in range(stride):
            c = arr[:, j].astype(np.float64)
            lo, hi = float(c.min()), float(c.max())
            q = np.zeros(len(c), "<u2") if hi == lo else np.round((c - lo) / (hi - lo) * 65535).astype("<u2")
            cols.append({"min": lo, "max": hi, "b64": base64.b64encode(q.tobytes()).decode()})
        (out / f"{name}.json").write_text(json.dumps({"n": len(arr), "stride": stride, "cols": cols}))
        print(f"{name}: {len(arr):,}개 → {(out / f'{name}.json').stat().st_size / 1e6:.1f}MB")
    shutil.copy(src / "scene.json", out / "scene.json")
    if (src / "labels.json").exists():          # 이름표(2b단계)
        shutil.copy(src / "labels.json", out / "labels.json")


if __name__ == "__main__":
    main()
