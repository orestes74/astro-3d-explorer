"""3단계: 사진에서 별을 지우고 성운을 3D 입자(가스·먼지)로 바꾸기

- 구름 거리: Gaia 별 중 거리가 확실한 별을 거리별로 묶어, 별 수가 몰리고 색이 붉어지는
  구간(먼지 구름 + 같은 구름에서 태어난 별 무리)의 중앙값으로 자동 추정
- 별 지우기: 작은 별은 형태학적 열기(opening), 밝은 별은 Gaia 위치 기준 마스크 후 인페인팅
- 가스: 별 없는 사진의 각 픽셀을 그 픽셀 방향의 시선 위, 구름 거리 근처에 입자로 배치.
  밝은 곳일수록 가스가 두껍다고 가정해 깊이 방향으로 넓게 흩뿌림 (해석임)
- 먼지(암흑 성운): 주변보다 어두운 영역을 빛을 가리는 입자로, 가스보다 약간 앞에 배치

사용법:
    python 3_nebula.py work/photo.jpg --work work/
"""
import argparse, json, pathlib
import numpy as np
import cv2
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def estimate_cloud_distance(stars):
    d, e = stars["dist_ly"], stars["rel_err"]
    good = (e < 0.15) & (d > 300) & (d < 4000)
    hist, edges = np.histogram(d[good], bins=np.arange(300, 4001, 100))
    # 주변 대비 별이 가장 많이 몰린 구간
    k = int(np.argmax(hist))
    lo, hi = edges[max(k - 2, 0)], edges[min(k + 3, len(edges) - 1)]
    m = good & (d >= lo) & (d < hi)
    return float(np.median(d[m])), (float(lo), float(hi)), int(m.sum())


def remove_stars(rgb, stars, scale):
    """rgb: float32 0..1 (축소본). scale: 원본→축소 배율"""
    lum = rgb.mean(axis=2)
    # 1) 작은 별: 열기 연산 (별보다 큰 구조만 남음)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = np.stack([cv2.morphologyEx(rgb[..., c], cv2.MORPH_OPEN, k) for c in range(3)], -1)
    opened = cv2.GaussianBlur(opened, (0, 0), 1.0)
    # 2) 밝은 별: Gaia 위치에 등급별 반경 마스크 → 인페인팅
    mask = np.zeros(lum.shape, np.uint8)
    bright = stars["gmag"] < 10.5
    for x, y, g in zip(stars["px"][bright] * scale, stars["py"][bright] * scale, stars["gmag"][bright]):
        # 반경은 축소본 픽셀 기준(격자 900px 가정으로 조정)
        r = int(np.clip(3 + (10.5 - g) ** 1.9 * 1.4, 3, 110) * rgb.shape[1] / 900)
        cv2.circle(mask, (int(round(x)), int(round(y))), r, 255, -1)
    # 마스크 안을 주변 값의 가중 평균으로 메움(정규화 합성곱). 큰 구멍일수록 넓게 번지게
    # 여러 크기로 계산해 작은 구멍은 세밀하게, 큰 구멍은 부드럽게 채운다.
    valid = (mask == 0).astype(np.float32)
    filled = opened.copy()
    hole = mask > 0
    for sigma in (4, 12, 30, 70):
        num = np.stack([cv2.GaussianBlur(opened[..., c] * valid, (0, 0), sigma) for c in range(3)], -1)
        den = cv2.GaussianBlur(valid, (0, 0), sigma)[..., None]
        est = num / np.maximum(den, 1e-4)
        need = hole & (den[..., 0] > 0.05)
        filled[need] = est[need]
        hole &= ~need
    # 경계값에서 매끄럽게 이어지도록 확산(라플라스 방정식 반복 풀이): 바깥 값은 고정, 안쪽만 갱신
    inside = (mask > 0)[..., None]
    for _ in range(400):
        filled = np.where(inside, cv2.GaussianBlur(filled, (0, 0), 2.0), opened)
    # 경계가 티 나지 않게 마스크 가장자리를 살짝 섞음
    soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 3)[..., None]
    painted = opened * (1 - soft) + filled * soft
    return np.clip(painted, 0, 1), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--work", default="work")
    ap.add_argument("--grid", type=int, default=900, help="가스 격자 가로 해상도")
    ap.add_argument("--thickness", type=float, default=14.0, help="가스층 최대 두께(광년, 가정)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    rng = np.random.default_rng(a.seed)

    meta = json.loads((work / "wcs.json").read_text())
    W, H = meta["width"], meta["height"]
    stars = dict(np.load(work / "stars.npz"))

    D, (lo, hi), n = estimate_cloud_distance(stars)
    print(f"구름 거리 추정: {D:.0f}광년 (별 밀집 구간 {lo:.0f}~{hi:.0f}광년, {n}개 별 기준)")

    gw = a.grid; gh = int(round(H * gw / W)); scale = gw / W
    im = Image.open(a.image).convert("RGB").resize((gw, gh), Image.LANCZOS)
    rgb = np.asarray(im, dtype=np.float32) / 255
    starless, mask = remove_stars(rgb, stars, scale)
    Image.fromarray((starless * 255).astype(np.uint8)).save(work / "starless.jpg", quality=92)
    print(f"별 지운 성운 이미지: {work/'starless.jpg'} ({gw}x{gh})")

    lum = starless.mean(axis=2)
    bg = np.percentile(lum, 8)
    signal = np.clip((lum - bg) / (np.percentile(lum, 99.7) - bg), 0, 1)

    # 픽셀 → 시선 방향 (사진 중심이 -z, 오른쪽 +x, 위 +y). 화각은 WCS 배율 기준
    pix_rad = np.radians(meta["scale_arcsec"] / 3600) / scale
    ys, xs = np.mgrid[0:gh, 0:gw]
    tx = (xs - gw / 2 + 0.5) * pix_rad
    ty = -(ys - gh / 2 + 0.5) * pix_rad

    # ── 가스 입자 ─────────────────────────────────────────────
    keep = signal > 0.035
    # 밝은 곳은 입자를 더 많이(최대 3겹) 깊이 방향으로 흩뿌림
    layers = 1 + (signal > 0.25).astype(int) + (signal > 0.55).astype(int)
    idx = np.repeat(np.flatnonzero(keep), layers[keep])
    s = signal.ravel()[idx]
    # 부드러운 큰 굴곡(구름 표면의 휘어짐) + 밝기 비례 두께
    warp = cv2.GaussianBlur(rng.standard_normal((gh, gw)).astype(np.float32), (0, 0), gw / 12)
    warp = warp / (np.abs(warp).max() + 1e-6) * a.thickness * 0.6
    dz = warp.ravel()[idx] + rng.normal(0, 1, len(idx)) * (0.15 + s) * a.thickness * 0.5
    dist = D + dz
    gx = tx.ravel()[idx] * dist + rng.uniform(-0.5, 0.5, len(idx)) * pix_rad * dist
    gy = ty.ravel()[idx] * dist + rng.uniform(-0.5, 0.5, len(idx)) * pix_rad * dist
    gz = -dist
    col = starless.reshape(-1, 3)[idx]
    # 겹친 입자 수만큼 밝기를 나눠 정면에서 볼 때 원래 사진 밝기가 되게 함
    col = col / layers.ravel()[idx][:, None]
    size = pix_rad * dist * 3.0
    gas = np.column_stack([gx, gy, gz]).astype(np.float32)
    print(f"가스 입자: {len(gas):,}개")

    # ── 먼지 입자 (주변보다 어두운 곳 = 빛을 가리는 먼지) ─────────
    local = cv2.GaussianBlur(lum, (0, 0), gw / 40)
    darkness = np.clip((local - lum) / (local + 0.02), 0, 1)
    # 밝은 성운 안쪽에 있는 어두운 띠만 먼지로 본다 (성운 가장자리와 빈 하늘의 경계는 제외)
    inside_neb = cv2.GaussianBlur((signal > 0.12).astype(np.float32), (0, 0), gw / 60) > 0.6
    darkness = cv2.GaussianBlur(darkness, (0, 0), 1.2) * inside_neb
    dkeep = darkness > 0.3
    didx = np.repeat(np.flatnonzero(dkeep), 2)
    dd = darkness.ravel()[didx]
    ddist = D - a.thickness * 0.35 + warp.ravel()[didx] + rng.normal(0, 1, len(didx)) * a.thickness * 0.25
    dust = np.column_stack([tx.ravel()[didx] * ddist, ty.ravel()[didx] * ddist, -ddist]).astype(np.float32)
    print(f"먼지 입자: {len(dust):,}개 (말머리·불꽃 성운의 어두운 띠)")

    np.savez_compressed(work / "nebula.npz", gas=gas, gas_rgb=col.astype(np.float32),
                        gas_size=size.astype(np.float32), dust=dust,
                        dust_alpha=np.clip(dd * 1.4, 0, 1).astype(np.float32),
                        dust_size=(pix_rad * ddist * 2.6).astype(np.float32))
    (work / "scene.json").write_text(json.dumps({
        "cloud_distance_ly": D, "cloud_window_ly": [lo, hi], "thickness_ly": a.thickness,
        "grid": [gw, gh], "pix_rad": pix_rad, "fov_x_deg": float(np.degrees(gw * pix_rad)),
        "fov_y_deg": float(np.degrees(gh * pix_rad))}, indent=1))


if __name__ == "__main__":
    main()
