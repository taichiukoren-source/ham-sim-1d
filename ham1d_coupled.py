"""
ham1d_coupled.py — 室内湿度 + 壁体 HAM 連成シミュレーション
=============================================================

設定項目:
  EPW_PATH    : EPW ファイルのパス
  T_IN        : 室内温度 [°C] (一定)
  PHI_IN0     : 初期室内相対湿度 [-]
  DT_MIN      : タイムステップ [分]  (1 = 1分刻み, 60 = 1時間刻み)
  EPW_START   : EPW の開始オフセット [h]  (0 = 1月1日0時)
  EPW_N       : EPW から読む時間数 [h]  (8760 = 年間)
  WARMUP_H    : warm-up 時間数 [h]
  SNAP_EVERY  : スナップショット間隔 [ステップ]  (可視化用)
"""

import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from materials import LAYERS, VB_INTERFACE
from weather   import load_epw, interpolate
from wall      import WallModel
from room      import RoomModel
from viz       import SimResult, plot_timeseries, plot_profiles

# ══════════════════════════════════════════════════════
# 設定
# ══════════════════════════════════════════════════════
EPW_PATH  = os.path.join(HERE, 'WeatherData',
                         'USA_CA_San.Francisco.Intl.AP.724940_TMY3.epw')
T_IN      = 20.0    # 室内温度 [°C] (一定)
PHI_IN0   = 0.50    # 初期室内相対湿度 [-]
DT_MIN    = 1       # タイムステップ [分]  ← ここを変えるだけ
EPW_START = 0       # 0 = 1月1日0時
EPW_N     = 8760    # 8760h = 年間  (短期なら 168 など)
WARMUP_H  = 168     # warm-up 時間数

SNAP_EVERY = 60     # 1時間ごとにスナップショット (dt=1min のとき)

# ══════════════════════════════════════════════════════
# 気象データ読み込み・補間
# ══════════════════════════════════════════════════════
print("気象データ読み込み中...")
wea_hourly = load_epw(EPW_PATH, start=EPW_START, n=EPW_N)
weather    = interpolate(wea_hourly, dt_min=DT_MIN) if DT_MIN < 60 \
             else wea_hourly
DT = DT_MIN * 60.0   # タイムステップ [s]

print(f"気象: {weather}")
print(f"dt={DT_MIN}min  総ステップ数: {weather.n:,}")

# ══════════════════════════════════════════════════════
# モデル生成
# ══════════════════════════════════════════════════════
print()
wall = WallModel(LAYERS, VB_INTERFACE, hc_int=8.0, hc_ext=25.0)
wall.initialize(PHI_IN0, T_IN, weather.T[0], weather.phi[0])

print()
room = RoomModel(
    wall    = wall,
    L=1.820, W=2.730, H=2.400,
    A_abs   = 2.730 * 2.400,
    ach     = 0.5,
    T_in    = T_IN,
    phi_in0 = PHI_IN0,
)

# ══════════════════════════════════════════════════════
# Warm-up (1時間刻みで実施)
# ══════════════════════════════════════════════════════
print()
wall.warmup(PHI_IN0, wea_hourly.T[0], wea_hourly.phi[0],
            dt=3600.0, n_hours=WARMUP_H)
room.sync_to_wall_with(wea_hourly.T[0], wea_hourly.phi[0])

# ══════════════════════════════════════════════════════
# メインループ
# ══════════════════════════════════════════════════════
n_steps = weather.n
print(f"\n連成シミュレーション開始  "
      f"dt={DT_MIN}min  {EPW_N}h ({n_steps:,}ステップ)\n")

# 記録配列 (時間単位で間引いて保存)
rec_phi_room: list[float] = []
rec_C_room  : list[float] = []
rec_J_wall  : list[float] = []
rec_phi_vbL : list[float] = []
rec_phi_vbR : list[float] = []
snaps_phi: list[np.ndarray] = []
snaps_T  : list[np.ndarray] = []
snaps_t  : list[int]        = []

# 進捗表示ヘッダ (24時間ごと)
REPORT_EVERY = 24 * 60 // DT_MIN   # 24時間分のステップ数
print(f"{'step':>8} {'day':>5} {'T_ext':>7} {'φ_ext':>6} "
      f"{'φ_room':>8} {'φ_vbL':>7} {'φ_vbR':>7}")
print("-" * 55)

t_start = time.perf_counter()

for s, (Te, phi_e) in enumerate(weather):
    J_wall = wall.step(room.phi_room, Te, phi_e, dt=DT)
    room.step(Te, phi_e, dt=DT)

    # SNAP_EVERY ステップごとに記録
    if s % SNAP_EVERY == 0:
        rec_phi_room.append(room.phi_room)
        rec_C_room.append(room.C_room * 1000)
        rec_J_wall.append(J_wall * room.A_abs * 3600 * 1000)
        rec_phi_vbL.append(wall.phi_vbL)
        rec_phi_vbR.append(wall.phi_vbR)

    # プロファイルスナップショット (6時間ごと)
    if s % (SNAP_EVERY * 6) == 0:
        snaps_phi.append(wall.phi)
        snaps_T.append(wall.T)
        snaps_t.append(s // SNAP_EVERY)

    # 進捗表示
    if s % REPORT_EVERY == 0:
        elapsed = time.perf_counter() - t_start
        eta = elapsed / (s + 1) * (n_steps - s - 1) if s > 0 else 0
        day = s * DT_MIN / 60 / 24
        print(f"{s:>8,} {day:>5.1f} {Te:>7.1f} {phi_e:>6.3f} "
              f"{room.phi_room:>8.4f} "
              f"{wall.phi_vbL:>7.4f} {wall.phi_vbR:>7.4f}"
              f"  [{elapsed:.0f}s 経過, ETA {eta:.0f}s]")

elapsed_total = time.perf_counter() - t_start
print(f"\n完了: {elapsed_total:.1f}s ({elapsed_total/60:.1f}min)")

# ══════════════════════════════════════════════════════
# 可視化
# ══════════════════════════════════════════════════════
hours_rec = np.arange(len(rec_phi_room)) * SNAP_EVERY * DT_MIN / 60

# 可視化用に1時間刻みの気象データを間引く
T_ext_rec   = weather.T[::SNAP_EVERY][:len(rec_phi_room)]
phi_ext_rec = weather.phi[::SNAP_EVERY][:len(rec_phi_room)]

result = SimResult(
    hours    = hours_rec,
    T_ext    = T_ext_rec,
    phi_ext  = phi_ext_rec,
    phi_room = np.array(rec_phi_room),
    C_room   = np.array(rec_C_room),
    J_wall   = np.array(rec_J_wall),
    phi_vbL  = np.array(rec_phi_vbL),
    phi_vbR  = np.array(rec_phi_vbR),
    snaps_phi= snaps_phi,
    snaps_T  = snaps_T,
    snaps_t  = snaps_t,
)

_wall_str = "Sugi 12mm | Gypsum 12.5mm | [VB Sd=20m] | GW24K 105mm"
_suffix   = f"San Francisco {EPW_N}h (EPW)  dt={DT_MIN}min  T_in=20°C"

plot_timeseries(
    result, phi_in0=PHI_IN0,
    title=(f"Coupled indoor humidity + wall HAM\n"
           f"Room: 1820×2730×2400mm  ACH=0.5  Wall: {_wall_str}\n{_suffix}"),
    save_path=os.path.join(HERE, 'ham1d_coupled.png'))

plot_profiles(
    result,
    x_cm=wall.centers * 100,
    cmat=wall.cell_materials,
    phi_in0=PHI_IN0,
    target_h=[0, 2160, 4380, 8760] if EPW_N >= 8760 else [0, 24, 72, 168],
    title=(f"Wall HAM profile (coupled)\n{_wall_str}\n{_suffix}"),
    save_path=os.path.join(HERE, 'ham1d_coupled_wall.png'))
