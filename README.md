# Dive into My Nebula (시범판)

내가 찍은 천체사진을 Gaia 실측 데이터로 3D 공간으로 바꾸고, 브라우저에서 그 속으로 들어가 돌아다니는 도구입니다.
여행 번호(시드)로 정해지는 랜덤 여행 영상과 성운 속 엽서를 기념품으로 저장할 수 있습니다.

## 무엇이 실제 데이터이고 무엇이 해석인가

| 요소 | 출처 |
|---|---|
| 별의 위치·거리·색 | ESA Gaia DR3 + Bailer-Jones 거리 (실측) |
| 아주 밝은 별 | Hipparcos (실측, 거리 오차 50% 이상인 별은 구름 거리에 배치) |
| 성운 구름까지의 거리 | 같은 방향 별들이 몰리고 붉어지는 거리에서 자동 추정 (데이터 기반 추정) |
| 성운의 두께·굴곡 | 밝기 기반 가정 (해석) |
| 별·성운 이름, 분광형 | SIMBAD 천체 데이터베이스 (실측 목록) |
| 장식용 먼 별 | 실제 데이터 아님 (끌 수 있음) |

## 만드는 순서

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pillow opencv-python-headless scipy astropy astroquery astroalign sep

# 1. 플레이트 솔빙: 사진의 하늘 좌표 계산 (--ra/--dec는 사진 안의 대략 좌표)
.venv/bin/python pipeline/1_solve.py work/photo.jpg --ra 85.19 --dec -2.05 --out work

# 2. 사진 범위의 Gaia 별을 실제 거리와 함께 받아 3D 좌표로
.venv/bin/python pipeline/2_gaia.py --wcs work/wcs.json --gmax 18 --out work

# 2b. (선택) 별·성운 이름 붙이기: SIMBAD 조회 → 알니탁, σ Ori, 불꽃 성운 등
.venv/bin/python pipeline/2b_names.py --work work

# 3. 별 지우기 + 성운을 3D 가스·먼지 입자로
.venv/bin/python pipeline/3_nebula.py work/photo.jpg --work work

# 4. 브라우저 뷰어용 데이터 내보내기
.venv/bin/python pipeline/4_export_web.py --work work --out viewer/data --title "내 성운"

# 5. 뷰어 실행 후 http://localhost:8765 접속
python3 -m http.server 8765 --directory viewer
```

## 뷰어 조작

- 마우스 드래그: 둘러보기 / W A S D: 이동 / Q E: 아래·위 / Shift: 빠르게
- 휠: 속도 / `[` `]`: 화각(줌) / Esc: 다이브·이동 멈춤
- 별 클릭: 이름·분광형·거리·온도·밝기 카드 → ✈ 이 별로 가기
- 별·성운 이름표: 이름 있는 별은 항상, 번호뿐인 별은 밝게 보일 때만 표시 (영상·엽서에도 찍힘)
- 🎲 다이브 시작: 여행 번호로 정해지는 랜덤 여행 (같은 번호 = 같은 여행)
- 영상으로 저장: 다이브를 WebM 영상으로 저장
- 🖼 엽서 저장: 지금 장면을 제목·거리·날짜가 들어간 PNG로 저장

## 출처 표기 (필수)

This work has made use of data from the European Space Agency (ESA) mission Gaia
(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).
Distances: Bailer-Jones et al. (2021). Bright stars: Hipparcos new reduction (van Leeuwen 2007).
Names: SIMBAD database, operated at CDS, Strasbourg, France (Wenger et al. 2000).

## 알려진 한계

- 플레이트 솔빙은 대략 좌표가 필요합니다 (ASTAP·astrometry.net 연동 예정).
- 별 지우기는 단순 방식이라 밝은 별 자리가 흐릿하게 메워집니다 (StarNet 등 연동 여지).
- 성운 속 깊이는 해석이며, 아주 가까이 다가가면 입자가 흩어져 보입니다.
- SIMBAD 본 서버(CDS)가 막힌 네트워크에서는 하버드 미러로 자동 전환합니다.
- Gaia 공개 서버는 2026-11-25부터 DR4 공개(12-02) 준비로 중단 예정입니다.
