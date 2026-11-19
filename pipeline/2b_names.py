"""2b단계(선택): 별과 성운의 이름 붙이기 (SIMBAD 천체 데이터베이스)

- 별: 2단계에서 받은 밝은 별의 Gaia DR3 / Hipparcos 번호를 SIMBAD에 조회해
  고유 이름(알니탁), 바이어 이름(ζ Ori), 플램스티드 번호(48 Ori), HD 번호, 분광형, 천체 종류를 받는다.
- 성운·성단: 사진 범위 안의 발광·반사·암흑 성운과 성단 중 이름(NAME)이나 NGC·IC 번호가 있는 것.
- SIMBAD는 Gaia 서버와 별개(프랑스 CDS)라 Gaia 점검 기간에도 쓸 수 있다.
  CDS 본 서버가 막히면 하버드 미러로 자동 전환.

출력: work/names.json

사용법:
    python 2b_names.py --work work/ --gmax 11.5
"""
import argparse, importlib.util, json, pathlib, re
import numpy as np
import pyvo

SERVERS = ["https://simbad.cds.unistra.fr/simbad/sim-tap",
           "https://simbad.harvard.edu/simbad/sim-tap"]

GREEK = {"alf": "α", "bet": "β", "gam": "γ", "del": "δ", "eps": "ε", "zet": "ζ", "eta": "η", "tet": "θ",
         "iot": "ι", "kap": "κ", "lam": "λ", "mu.": "μ", "nu.": "ν", "ksi": "ξ", "omi": "ο", "pi.": "π",
         "rho": "ρ", "sig": "σ", "tau": "τ", "ups": "υ", "phi": "φ", "chi": "χ", "psi": "ψ", "ome": "ω"}
# 자주 나오는 고유 이름의 한글 표기 (없으면 영문 그대로)
KO_STAR = {"Alnitak": "알니탁", "Alnilam": "알닐람", "Mintaka": "민타카", "Betelgeuse": "베텔게우스",
           "Rigel": "리겔", "Bellatrix": "벨라트릭스", "Saiph": "사이프", "Meissa": "메이사",
           "Hatysa": "하티사", "Tabit": "타비트", "Polaris": "북극성", "Deneb": "데네브", "Vega": "베가",
           "Sadr": "사드르", "Alderamin": "알데라민", "Errai": "에라이", "Albireo": "알비레오",
           "Aldebaran": "알데바란", "Antares": "안타레스", "Sirius": "시리우스", "Capella": "카펠라"}
KO_NEB = {"Flame Nebula": "불꽃 성운", "Horsehead Nebula": "말머리 성운", "sig Ori Cluster": "시그마 오리온 성단",
          "Iris Nebula": "아이리스 성운", "Orion Nebula": "오리온 대성운", "Running Man Nebula": "달리는 사람 성운",
          "Pleiades": "플레이아데스 성단", "Rosette Nebula": "장미 성운", "North America Nebula": "북아메리카 성운",
          "Pelican Nebula": "펠리컨 성운", "Eagle Nebula": "독수리 성운", "Lagoon Nebula": "석호 성운",
          "Trifid Nebula": "삼렬 성운", "Heart Nebula": "하트 성운", "Soul Nebula": "영혼 성운",
          "Elephant's Trunk Nebula": "코끼리 코 성운", "Crescent Nebula": "초승달 성운", "Veil Nebula": "베일 성운",
          "Cone Nebula": "원뿔 성운", "Christmas Tree Cluster": "크리스마스트리 성단"}
KO_OTYPE = {"*": "별", "**": "쌍성", "SB*": "분광 쌍성", "EB*": "식쌍성", "V*": "변광성", "Y*O": "갓 태어난 별",
            "Y*?": "갓 태어난 별 후보", "TT*": "황소자리 T형 별 (아기 별)", "Or*": "오리온형 변광성", "Em*": "방출선 별",
            "Be*": "Be 별", "Ae*": "허빅 Ae/Be 별", "BY*": "BY 용자리형 변광성", "RG*": "적색 거성", "s*b": "청색 초거성",
            "s*r": "적색 초거성", "PM*": "고유운동 큰 별", "HB*": "수평가지 별", "LP*": "장주기 변광성", "Pu*": "맥동 변광성",
            "HII": "발광 성운", "RNe": "반사 성운", "DNe": "암흑 성운", "GNe": "성운", "OpC": "산개 성단",
            "Cl*": "성단", "SFR": "별 탄생 지역", "EmO": "방출 천체"}
NEB_TYPES = ("HII", "RNe", "DNe", "GNe", "OpC", "Cl*", "SFR", "EmO")


def sp_korean(sp):
    """분광형(예: O9.7Ib) → '아주 뜨거운 청색 초거성' 같은 쉬운 설명"""
    m = re.match(r"^([OBAFGKM])[\d.]*\s*(Ia|Ib|I|II|III|IV|V)?", sp or "")
    if not m:
        return ""
    col = {"O": "아주 뜨거운 청색", "B": "뜨거운 청백색", "A": "백색", "F": "황백색", "G": "태양 같은 노란",
           "K": "주황색", "M": "붉은"}[m.group(1)]
    cls = {"Ia": "초거성", "Ib": "초거성", "I": "초거성", "II": "밝은 거성", "III": "거성", "IV": "준거성",
           "V": "주계열 별"}.get(m.group(2), "별")
    return f"{col} {cls}"


SP_T = {"O": (45000, 31000), "B": (30000, 10500), "A": (9800, 7600), "F": (7300, 6100),
        "G": (5900, 5300), "K": (5200, 3900), "M": (3850, 2600)}   # 0형 → 9형 대략 표면 온도


def sp_temp(sp):
    m = re.match(r"^([OBAFGKM])(\d(?:\.\d)?)?", sp or "")
    if not m:
        return None
    hi, lo = SP_T[m.group(1)]
    sub = float(m.group(2) or 5) / 9.5
    return int(round(hi + (lo - hi) * sub, -2))


def tap_search(q):
    last = None
    for url in SERVERS:
        try:
            return pyvo.dal.TAPService(url).search(q, maxrec=20000).to_table()
        except Exception as e:  # noqa: BLE001 - 다음 서버로
            last = e
            print(f"  {url} 실패 → 다음 서버 시도 ({str(e).splitlines()[0][:80]})")
    raise RuntimeError(f"SIMBAD 조회 실패: {last}")


def star_name(ids):
    """SIMBAD 식별자 목록 → (표시 이름, 등급 1=이름 있는 별 / 2=번호뿐, 보조 이름들)"""
    ids = [s.strip() for s in ids.split("|")]
    proper = next((s[5:] for s in ids if s.startswith("NAME ")), None)
    bayer = flam = var = hd = hip = None
    for s in ids:
        m = re.match(r"^\* ([a-z]{2}[a-z.])(\d{0,2}) (\w{3})( [A-Z])?$", s)
        if m and m.group(1) in GREEK and not bayer:
            bayer = f"{GREEK[m.group(1)]}{m.group(2)} {m.group(3)}{m.group(4) or ''}"
        m = re.match(r"^\*\s+(\d+) (\w{3})$", s)
        if m and not flam:
            flam = f"{m.group(1)} {m.group(2)}"
        if s.startswith("V* ") and not var:
            var = s[3:]
        if s.startswith("HD ") and not hd:
            hd = "HD " + s[3:].strip()
        if s.startswith("HIP ") and not hip:
            hip = "HIP " + s[4:].strip()
    alt = [x for x in (proper, bayer, flam, var, hd, hip) if x]
    if proper:
        return KO_STAR.get(proper, proper), 1, alt
    if bayer or flam:
        return bayer or flam, 1, alt
    if var or hd or hip:
        return var or hd or hip, 2, alt
    return None, 3, alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--gmax", type=float, default=11.5, help="이름을 찾을 별의 최대 G등급")
    a = ap.parse_args()
    work = pathlib.Path(a.work)
    s = dict(np.load(work / "stars.npz"))

    # ── 별 이름 ─────────────────────────────────────────────
    cand = np.flatnonzero(s["gmag"] < a.gmax)
    key = {("Gaia DR3 %d" % v if v > 0 else "HIP %d" % -v): int(i) for i, v in zip(cand, s["source_id"][cand])}
    print(f"이름 조회 대상 별: {len(key)}개 (G < {a.gmax})")
    stars = {}
    names = list(key)
    for k in range(0, len(names), 300):
        part = names[k:k + 300]
        q = ("SELECT i.id AS q, b.main_id, b.otype, b.sp_type, ids.ids FROM ident AS i "
             "JOIN basic AS b ON b.oid = i.oidref JOIN ids ON ids.oidref = b.oid WHERE i.id IN (%s)"
             % ",".join("'%s'" % x for x in part))
        for r in tap_search(q):
            name, tier, alt = star_name(str(r["ids"]))
            if not name:
                continue
            ot = str(r["otype"]).strip()
            stars[key[str(r["q"]).strip()]] = {
                "name": name, "tier": tier, "alt": [x for x in alt if x != name][:3],
                "sp": str(r["sp_type"] or "").strip(), "sp_ko": sp_korean(str(r["sp_type"] or "").strip()),
                "temp_sp": sp_temp(str(r["sp_type"] or "").strip()), "otype": ot, "type_ko": KO_OTYPE.get(ot, ot)}
    t1 = sum(v["tier"] == 1 for v in stars.values())
    print(f"이름 찾음: {len(stars)}개 (고유·바이어·플램스티드 이름 {t1}개, 나머지는 HD 등 번호)")
    for i, v in sorted(stars.items(), key=lambda kv: s["gmag"][kv[0]])[:8]:
        print(f"  G={s['gmag'][i]:5.2f}  {v['name']:<14} {v['sp']:<14} {v['type_ko']}")

    # ── 성운·성단 이름 ──────────────────────────────────────
    spec = importlib.util.spec_from_file_location("gaia2", pathlib.Path(__file__).with_name("2_gaia.py"))
    g2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g2)
    wcs, meta = g2.load_wcs(work / "wcs.json")
    W, H = meta["width"], meta["height"]
    f, right, up = g2.view_basis(wcs, W, H)
    c = meta["center"]; fov_w = W * meta["scale_arcsec"] / 3600; fov_h = H * meta["scale_arcsec"] / 3600
    box = max(fov_w, fov_h) * 1.1
    q = ("SELECT b.main_id, b.otype, b.ra, b.dec, b.galdim_majaxis, ids.ids FROM basic AS b "
         "JOIN ids ON ids.oidref = b.oid WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), "
         f"BOX('ICRS', {c[0]}, {c[1]}, {box / np.cos(np.radians(c[1]))}, {box}))=1 "
         f"AND b.otype IN ({','.join(repr(t) for t in NEB_TYPES)})")
    neb = []
    for r in tap_search(q):
        ids = [x.strip() for x in str(r["ids"]).split("|")]
        named = [x[5:] for x in ids if x.startswith("NAME ")]
        cat = [re.sub(r"\s+", " ", x) for x in ids if re.match(r"^(NGC|IC|M|Sh2-|B|LDN|vdB)\s+\d", x)]
        ko = next((KO_NEB[n] for n in named if n in KO_NEB), None)
        if ko is None and named and r["otype"] == "Cl*":
            continue                                  # 이름만 있는 소형 적외선 성단 등은 생략
        label = ko or (named[0] if named else None) or (cat[0] if cat else None)
        if not label:
            continue
        ra, dec = float(r["ra"]), float(r["dec"])
        px, py = wcs.world_to_pixel_values(ra, dec)
        if not (0 <= px < W and 0 <= py < H):
            continue
        u = g2.radec_to_unit(np.array([ra]), np.array([dec]))[0]
        neb.append({"name": label, "alt": [x for x in (named + cat) if x != label][:3],
                    "otype": str(r["otype"]), "type_ko": KO_OTYPE.get(str(r["otype"]), str(r["otype"])),
                    "ra": ra, "dec": dec, "dir": [float(u @ right), float(u @ up), float(-(u @ f))],
                    "rank": 0 if ko else 1 if named else 2})
    # 같은 자리(6각분 이내)에 겹치면 이름 있는 쪽만 (예: NGC 2024 → 불꽃 성운)
    neb.sort(key=lambda n: n["rank"])
    keep = []
    for n in neb:
        if all(np.degrees(np.arccos(np.clip(np.dot(n["dir"], m["dir"]) /
               np.linalg.norm(n["dir"]) / np.linalg.norm(m["dir"]), -1, 1))) * 60 > 6 for m in keep):
            keep.append(n)
        else:
            m = min(keep, key=lambda m: -np.dot(n["dir"], m["dir"]))
            m["alt"] = (m["alt"] + [n["name"]])[:4]
    print(f"성운·성단 이름: {len(keep)}개 → " + ", ".join(n["name"] for n in keep))

    (work / "names.json").write_text(json.dumps(
        {"stars": {str(k): v for k, v in stars.items()}, "nebulae": keep,
         "credits": "Names: SIMBAD database, CDS, Strasbourg (Wenger et al. 2000)"},
        ensure_ascii=False, indent=1))
    print(f"저장: {work / 'names.json'}")


if __name__ == "__main__":
    main()
