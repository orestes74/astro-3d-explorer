"""4단계: 브라우저 뷰어용 데이터 내보내기

출력 (viewer/data/):
    stars.bin  float32 x 7 : x, y, z, r, g, b, 절대등급
    gas.bin    float32 x 7 : x, y, z, r, g, b, 크기(광년)
    dust.bin   float32 x 5 : x, y, z, 불투명도, 크기(광년)
    scene.json            : 구름 거리, 화각, 볼거리 지점(랜덤 여행 경유지) 등

사용법:
    python 4_export_web.py --work work/ --out viewer/data --title "불꽃·말머리 성운"
"""
import argparse, json, pathlib, datetime
import numpy as np


def bprp_to_rgb(bprp):
    """Gaia BP-RP 색 지수 -> 표면 온도 -> 흑체 색(RGB 0..1)"""
    c = np.nan_to_num(bprp, nan=0.8)
    bv = np.clip(0.82 * c - 0.05, -0.4, 2.0)                       # 대략적인 B-V 환산
    T = 4600 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62))   # Ballesteros 식
    t = np.clip(T, 1000, 40000) / 100
    r = np.where(t <= 66, 255, 329.7 * np.maximum(t - 60, 1e-3) ** -0.1332)
    g = np.where(t <= 66, 99.47 * np.log(t) - 161.12, 288.12 * np.maximum(t - 60, 1e-3) ** -0.0755)
    b = np.where(t >= 66, 255, np.where(t <= 19, 0, 138.52 * np.log(np.maximum(t - 10, 1e-3)) - 305.04))
    rgb = np.clip(np.column_stack([r, g, b]) / 255, 0, 1)
    return rgb / np.maximum(rgb.max(axis=1, keepdims=True), 1e-6), T


def pick_points(xyz, weight, n, min_sep):
    """가중치가 큰 순서로 고르되 서로 min_sep(광년) 이상 떨어진 지점만"""
    order = np.argsort(-weight)
    out = []
    for i in order[:200000]:
        p = xyz[i]
        # 같은 시선 위 깊이만 다른 점은 같은 곳으로 보고, 화면 방향(x, y) 거리로만 판단
        if all(np.linalg.norm(p[:2] - q[:2]) > min_sep for q in out):
            out.append(p)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="viewer/data")
    ap.add_argument("--title", default="My Nebula")
    a = ap.parse_args()
    work, out = pathlib.Path(a.work), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    scene = json.loads((work / "scene.json").read_text())
    D = scene["cloud_distance_ly"]
    s = dict(np.load(work / "stars.npz"))
    neb = dict(np.load(work / "nebula.npz"))

    # 별
    xyz = s["xyz"].astype(np.float64)
    dist = s["dist_ly"]
    unsure = ~(s["rel_err"] < 0.5)       # 거리 오차 50% 이상(또는 미상) -> 구름 거리에 둠
    xyz[unsure] *= (D / dist[unsure])[:, None]
    dist2 = np.linalg.norm(xyz, axis=1)
    absmag = s["gmag"] - 5 * np.log10(dist2 / 3.26156 / 10)
    rgb, T = bprp_to_rgb(s["bprp"])
    stars = np.column_stack([xyz, rgb, absmag]).astype(np.float32)
    stars.tofile(out / "stars.bin")

    gas = np.column_stack([neb["gas"], neb["gas_rgb"], neb["gas_size"]]).astype(np.float32)
    gas.tofile(out / "gas.bin")
    dust = np.column_stack([neb["dust"], neb["dust_alpha"], neb["dust_size"]]).astype(np.float32)
    dust.tofile(out / "dust.bin")

    # 볼거리 지점 (랜덤 여행 경유지)
    lum = neb["gas_rgb"].sum(axis=1)
    pois = []
    for p in pick_points(neb["gas"].astype(np.float64), lum, 6, 6.0):
        pois.append({"type": "gas", "pos": p.round(2).tolist()})
    for p in pick_points(neb["dust"].astype(np.float64), neb["dust_alpha"], 3, 5.0):
        pois.append({"type": "dust", "pos": p.round(2).tolist()})
    # 이름표 (2b단계 결과가 있으면)
    names_path = work / "names.json"
    names = json.loads(names_path.read_text()) if names_path.exists() else {"stars": {}, "nebulae": []}
    named = {int(k): v for k, v in names["stars"].items()}

    near_cloud = np.abs(dist2 - D) < 200
    for i in np.argsort(absmag + np.where(near_cloud, 0, 99))[:4]:
        pois.append({"type": "star", "i": int(i), "pos": xyz[i].round(2).tolist(),
                     "name": named.get(int(i), {}).get("name"),
                     "temp_k": int(named.get(int(i), {}).get("temp_sp") or T[i]),
                     "abs_mag": round(float(absmag[i]), 2)})

    # 별 정보 카드·이름표용: 별 순서는 stars.bin과 같음
    sid = s["source_id"]
    labels = {
        "ids": [("Gaia DR3 %d" % v) if v > 0 else ("HIP %d" % -v) for v in sid],
        "rel_err": np.round(np.nan_to_num(s["rel_err"], nan=9.99), 3).tolist(),
        "dist_ly": np.round(dist, 1).tolist(),          # 실측 거리 (구름에 옮긴 별도 원래 값)
        "placed": np.flatnonzero(unsure).tolist(),       # 거리 불확실해 구름 거리에 둔 별
        "temp_k": np.round(T, -1).astype(int).tolist(),
        "named": {str(k): v for k, v in named.items()},
        "nebulae": [{**{k: n[k] for k in ("name", "alt", "type_ko")},
                     "pos": (np.array(n["dir"]) * D).round(2).tolist()} for n in names["nebulae"]],
    }
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, separators=(",", ":")))

    meta = {
        "title": a.title,
        "created": datetime.date.today().isoformat(),
        "cloud_distance_ly": round(D, 1),
        "thickness_ly": scene["thickness_ly"],
        "fov_x_deg": scene["fov_x_deg"], "fov_y_deg": scene["fov_y_deg"],
        "counts": {"stars": len(stars), "gas": len(gas), "dust": len(dust)},
        "stars_placed_at_cloud": int(unsure.sum()),
        "pois": pois,
        "credits": "Star positions and distances: ESA/Gaia/DPAC (Gaia DR3), Bailer-Jones et al. 2021; "
                   "bright stars: Hipparcos (van Leeuwen 2007). Names: SIMBAD, CDS, Strasbourg. "
                   "Nebula depth is an artistic interpretation.",
    }
    (out / "scene.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    mb = sum(f.stat().st_size for f in out.glob("*.bin")) / 1e6
    print(f"별 {len(stars):,} / 가스 {len(gas):,} / 먼지 {len(dust):,} 입자, 데이터 {mb:.1f}MB")
    print(f"거리 불확실해 구름 거리에 둔 별: {int(unsure.sum())}개, 볼거리 지점 {len(pois)}곳")


if __name__ == "__main__":
    main()
