"""2단계: 사진 범위의 Gaia 별을 실제 거리와 함께 받아 3D 좌표로 바꾸기

- 거리: Bailer-Jones 거리 카탈로그(external.gaiaedr3_distance, r_med_geo)를 우선 사용
  (시차를 단순히 뒤집으면 먼 별의 오차가 커지기 때문)
- 좌표계: 관측자(지구)가 원점, 사진 중심 방향이 -Z, 단위는 광년
  x: 사진의 오른쪽, y: 사진의 위쪽

사용법:
    python 2_gaia.py --wcs work/wcs.json --gmax 18 --out work/
"""
import argparse, json, pathlib
import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS
from astroquery.gaia import Gaia

PC_TO_LY = 3.26156


def load_wcs(path):
    meta = json.loads(pathlib.Path(path).read_text())
    hdr = Header()
    for k, v in meta["header"].items():
        try:
            v = float(v) if k not in ("CTYPE1", "CTYPE2", "RADESYS", "CUNIT1", "CUNIT2") else v
        except ValueError:
            pass
        hdr[k] = v
    return WCS(hdr), meta


def radec_to_unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def view_basis(wcs, W, H):
    """사진 중심 방향과 사진의 오른쪽/위쪽 방향을 하늘 단위벡터로 구한다."""
    c = wcs.pixel_to_world(W / 2, H / 2)
    r = wcs.pixel_to_world(W / 2 + 50, H / 2)
    t = wcs.pixel_to_world(W / 2, H / 2 - 50)   # 이미지 y는 아래로 증가
    f = radec_to_unit(c.ra.deg, c.dec.deg)[0]
    right = radec_to_unit(r.ra.deg, r.dec.deg)[0] - f
    up = radec_to_unit(t.ra.deg, t.dec.deg)[0] - f
    right -= f * right.dot(f); right /= np.linalg.norm(right)
    up -= f * up.dot(f) + right * up.dot(right); up /= np.linalg.norm(up)
    return f, right, up


SYNC_LIMIT = 2000  # Gaia 공개 서버 동기 조회는 한 번에 2,000행까지


def fetch_box(ra1, ra2, dec1, dec2, gmax, depth=0):
    """적경·적위 사각형 영역을 조회. 2,000행에 걸리면 4등분해서 다시 조회."""
    from astropy.table import vstack
    q = f"""SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error,
                   g.phot_g_mean_mag, g.bp_rp, d.r_med_geo, d.r_lo_geo, d.r_hi_geo
            FROM gaiadr3.gaia_source AS g
            JOIN external.gaiaedr3_distance AS d ON d.source_id = g.source_id
            WHERE g.ra BETWEEN {ra1} AND {ra2} AND g.dec BETWEEN {dec1} AND {dec2}
            AND g.phot_g_mean_mag < {gmax}"""
    t = Gaia.launch_job(q).get_results()
    if len(t) < SYNC_LIMIT:
        return t
    rm, dm = (ra1 + ra2) / 2, (dec1 + dec2) / 2
    parts = [fetch_box(r1, r2, d1, d2, gmax, depth + 1)
             for r1, r2 in ((ra1, rm), (rm, ra2)) for d1, d2 in ((dec1, dm), (dm, dec2))]
    # BETWEEN은 경계를 포함하므로 중복 제거
    from astropy.table import unique
    return unique(vstack(parts), keys="source_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wcs", default="work/wcs.json")
    ap.add_argument("--gmax", type=float, default=18.0)
    ap.add_argument("--out", default="work")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    wcs, meta = load_wcs(a.wcs)
    W, H = meta["width"], meta["height"]
    ra0, dec0 = meta["center"]
    half_diag = np.hypot(W, H) / 2 * meta["scale_arcsec"] / 3600 * 1.02

    # 사진 네 모서리를 감싸는 적경·적위 사각형 (경계 여유 2%)
    cx = np.array([0, W, W, 0, W / 2]); cy = np.array([0, 0, H, H, H / 2])
    cra, cdec = wcs.pixel_to_world_values(cx, cy)
    pad = 0.02 * (cra.max() - cra.min())
    box = (cra.min() - pad, cra.max() + pad, cdec.min() - pad, cdec.max() + pad)
    print(f"Gaia 조회 중... RA {box[0]:.2f}~{box[1]:.2f}, Dec {box[2]:.2f}~{box[3]:.2f}, G<{a.gmax}")
    t = fetch_box(*box, gmax=a.gmax)
    print(f"받은 별: {len(t)}개")

    def col(name):
        return np.ma.filled(np.ma.asarray(t[name], dtype=float), np.nan)

    # 아주 밝은 별은 Gaia에 없거나 거리가 없어서 Hipparcos(신규 처리본)로 보충
    hq = f"""SELECT hip, ra, dec, plx, e_plx, hp_mag, b_v FROM public.hipparcos_newreduction
             WHERE ra BETWEEN {box[0]} AND {box[1]} AND dec BETWEEN {box[2]} AND {box[3]}
             AND hp_mag < 9 AND plx > 0"""
    hip = Gaia.launch_job(hq).get_results()
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    gcoord = SkyCoord(col("ra") * u.deg, col("dec") * u.deg)
    hcoord = SkyCoord(np.array(hip["ra"], float) * u.deg, np.array(hip["dec"], float) * u.deg)
    _, sep2d, _ = hcoord.match_to_catalog_sky(gcoord)
    gmag_all = col("phot_g_mean_mag")
    idx, _, _ = hcoord.match_to_catalog_sky(gcoord)
    # Gaia에 같은 별이 없거나, 있어도 Hipparcos보다 2등급 넘게 어둡게 잡힌 경우(포화) 추가
    new = (sep2d.arcsec > 5) | (gmag_all[idx] - np.array(hip["hp_mag"], float) > 2)
    hip = hip[new]
    print(f"Hipparcos 밝은 별 보충: {len(hip)}개")
    hip_ra = np.array(hip["ra"], float); hip_dec = np.array(hip["dec"], float)
    hip_r = 1000.0 / np.array(hip["plx"], float)
    hip_err = np.array(hip["e_plx"], float) / np.array(hip["plx"], float)
    hip_g = np.array(hip["hp_mag"], float)
    hip_bprp = np.array(hip["b_v"], float) * 1.2   # B-V를 BP-RP로 대략 환산

    ra = np.concatenate([col("ra"), hip_ra]); dec = np.concatenate([col("dec"), hip_dec])
    px, py = wcs.world_to_pixel_values(ra, dec)
    inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)

    r_pc = np.concatenate([col("r_med_geo"), hip_r])
    has_dist = ~np.isnan(r_pc)
    rel_err = np.concatenate([(col("r_hi_geo") - col("r_lo_geo")) / 2 / col("r_med_geo"), hip_err])

    gmag = np.concatenate([col("phot_g_mean_mag"), hip_g])
    bprp = np.concatenate([col("bp_rp"), hip_bprp])
    is_hip = np.concatenate([np.zeros(len(t), bool), np.ones(len(hip), bool)])
    source_id = np.concatenate([np.array(t["source_id"], np.int64), -np.array(hip["hip"], np.int64)])

    f, right, up = view_basis(wcs, W, H)
    u = radec_to_unit(ra, dec)
    dist_ly = r_pc * PC_TO_LY
    # 관측자 원점, 화면 오른쪽 x, 위 y, 사진 안쪽(멀어지는 방향) -z
    xyz = np.column_stack([u @ right, u @ up, -(u @ f)]) * dist_ly[:, None]

    sel = inside & has_dist
    abs_g = gmag - 5 * np.log10(r_pc / 10.0)
    np.savez_compressed(out / "stars.npz",
                        xyz=xyz[sel].astype(np.float32), gmag=gmag[sel], abs_g=abs_g[sel],
                        bprp=bprp[sel], dist_ly=dist_ly[sel], rel_err=rel_err[sel],
                        px=px[sel], py=py[sel], source_id=source_id[sel], is_hip=is_hip[sel])
    # 거리 없는 별(아주 어둡거나 측정 불량)은 배경으로만 사용
    bg = inside & ~has_dist
    np.savez_compressed(out / "stars_nodist.npz", px=px[bg], py=py[bg], gmag=gmag[bg], bprp=bprp[bg])

    d = dist_ly[sel]
    print(f"사진 안 별: {inside.sum()}개 / 거리 있음 {sel.sum()}개 / 없음 {bg.sum()}개")
    print(f"거리 분포(광년): 10%={np.nanpercentile(d,10):.0f} 50%={np.nanpercentile(d,50):.0f} "
          f"90%={np.nanpercentile(d,90):.0f}, 가장 가까운 {np.nanmin(d):.1f}")
    near = sel & (dist_ly > 1100) & (dist_ly < 1600)
    print(f"1,100~1,600광년(오리온 B 구름 부근) 별: {near.sum()}개")
    # 밝은 별 확인
    order = np.argsort(gmag[sel])[:5]
    for i in order:
        print(f"  밝은 별 G={gmag[sel][i]:.2f} 거리 {d[i]:.0f}광년 (±{rel_err[sel][i]*100:.0f}%)")


if __name__ == "__main__":
    main()
