"""1단계: 플레이트 솔빙 (사진의 각 픽셀이 하늘의 어느 좌표인지 알아내기)

사진에서 밝은 별을 찾고, 대략의 중심 좌표 주변 Gaia 밝은 별과 배치(삼각형 모양)를 맞춘 뒤
WCS(픽셀↔하늘좌표 변환식)를 계산한다.

사용법:
    python 1_solve.py 사진.jpg --ra 85.19 --dec -1.94 --radius 1.8 --out work/
    (--ra/--dec: 사진 안에 있는 대략의 좌표. 대상 천체 이름으로 찾아도 됨)
"""
import argparse, json, pathlib
import numpy as np
from PIL import Image
import sep, astroalign
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs.utils import fit_wcs_from_points
from astroquery.gaia import Gaia

Image.MAX_IMAGE_PIXELS = None


def detect_stars(gray, n=250):
    data = np.ascontiguousarray(gray.astype(np.float32))
    bkg = sep.Background(data, bw=64, bh=64)
    sub = data - bkg
    objs = sep.extract(sub, 5.0, err=bkg.globalrms, minarea=6)
    objs = objs[np.argsort(-objs["flux"])][:n]
    return np.column_stack([objs["x"], objs["y"]])


def gaia_bright(ra, dec, radius, gmax):
    q = f"""SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source
            WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra},{dec},{radius}))
            AND phot_g_mean_mag < {gmax} ORDER BY phot_g_mean_mag"""
    return Gaia.launch_job(q).get_results()


def tangent(ra, dec, ra0, dec0):
    """하늘 좌표 → 접평면 좌표(도)"""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--radius", type=float, default=1.8, help="Gaia 조회 반경(도)")
    ap.add_argument("--gmax", type=float, default=11.5)
    ap.add_argument("--downscale", type=int, default=4)
    ap.add_argument("--out", default="work")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    im = Image.open(a.image).convert("L")
    W, H = im.size
    ds = a.downscale
    small = np.asarray(im.resize((W // ds, H // ds), Image.LANCZOS), dtype=np.float32)
    img_xy = detect_stars(small)
    print(f"사진 {W}x{H}, 검출 별 {len(img_xy)}개 (1/{ds} 축소본)")

    cat = gaia_bright(a.ra, a.dec, a.radius, a.gmax)
    print(f"Gaia 밝은 별 {len(cat)}개 (G<{a.gmax}, 반경 {a.radius}°)")
    xi, eta = tangent(np.array(cat["ra"]), np.array(cat["dec"]), a.ra, a.dec)
    # 북쪽 위·동쪽 왼쪽 가정 (회전·배율은 astroalign이 찾음)
    cat_xy = np.column_stack([-xi, -eta]) * 1000.0

    T, (src, dst) = astroalign.find_transform(cat_xy, img_xy, max_control_points=60)
    print(f"배치 일치: {len(src)}쌍, 회전 {np.degrees(T.rotation):.2f}°, 배율 {T.scale:.4f}")

    # 전체 Gaia 별을 사진 위로 투영해 가까운 검출 별과 짝짓기
    proj = T(cat_xy)
    tree = cKDTree(img_xy)
    d, idx = tree.query(proj)
    ok = d < 2.0
    px = img_xy[idx[ok]] * ds + (ds - 1) / 2.0
    sky = SkyCoord(np.array(cat["ra"])[ok] * u.deg, np.array(cat["dec"])[ok] * u.deg)
    wcs = fit_wcs_from_points((px[:, 0], px[:, 1]), sky, projection="TAN", sip_degree=2)

    # 잔차 확인
    rx, ry = wcs.world_to_pixel(sky)
    res = np.hypot(rx - px[:, 0], ry - px[:, 1])
    cx, cy = wcs.pixel_to_world(W / 2, H / 2).ra.deg, wcs.pixel_to_world(W / 2, H / 2).dec.deg
    scale = np.mean(np.abs(np.linalg.svd(wcs.pixel_scale_matrix, compute_uv=False))) * 3600
    print(f"WCS 맞춤: {ok.sum()}개 별, 잔차 중앙값 {np.median(res):.2f}px, "
          f"중심 RA {cx:.4f} Dec {cy:.4f}, 배율 {scale:.2f}\"/px, "
          f"화각 {W*scale/3600:.2f}°x{H*scale/3600:.2f}°")

    hdr = wcs.to_header(relax=True)
    (out / "wcs.json").write_text(json.dumps({
        "header": {k: hdr[k] for k in hdr}, "width": W, "height": H,
        "center": [cx, cy], "scale_arcsec": scale, "matched": int(ok.sum()),
        "residual_px": float(np.median(res))}, indent=1, default=str))
    print(f"저장: {out/'wcs.json'}")


if __name__ == "__main__":
    main()
