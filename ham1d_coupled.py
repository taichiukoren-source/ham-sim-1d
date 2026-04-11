"""
ham1d_coupled.py — 室内湿度 + 壁体 HAM 連成シミュレーション
=============================================================

設定項目:
  EPW_PATH  : EPW ファイルのパス
  T_IN      : 室内温度 [°C] (一定)
  PHI_IN0   : 初期室内相対湿度 [-]
  DT        : タイムステップ [s]
  EPW_START : EPW の開始時刻オフセット (0 = 1月1日0時)
  EPW_N     : シミュレーション時間数 [h]
  WARMUP_H  : warm-up 時間数 [h]
"""

import os
import sys
import numpy as np

# ── モジュールの場所を sys.path に追加 ──────────────
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from materials import LAYERS, VB_INTERFACE, phi_to_C, C_to_phi, p_sat
from weather   import load_epw, WeatherData
from wall      import WallModel
from room      import RoomModel
from viz       import SimResult, plot_timeseries, plot_profiles

# ══════════════════════════════════════════════════════
# 設定
# ══════════════════════════════════════════════════════
EPW_PATH  = os.path.join(HERE, 'WeatherData',
                         'USA_CA_San.Francisco.Intl.AP.724940_TMY3.epw')
T_IN      = 20.0    # 室内温度 [°C]
PHI_IN0   = 0.50    # 初期室内相対湿度 [-]
DT        = 3600.0  # タイムステップ [s]
EPW_START = 0       # 1月1日0時から
EPW_N     = 168     # 168h = 1週間

WARMUP_H  = 168     # warm-up 時間数 [h]

# ══════════════════════════════════════════════════════
# 気象データ読み込み
# ══════════════════════════════════════════════════════
weather = load_epw(EPW_PATH, start=EPW_START, n=EPW_N)
print(f"\n気象: {weather}")

# ══════════════════════════════════════════════════════
# モデル生成
# ══════════════════════════════════════════════════════
print()
wall = WallModel(LAYERS, VB_INTERFACE, hc_int=8.0, hc_ext=25.0)
wall.initialize(PHI_IN0, T_IN, weather.T[0], weather.phi[0])

print()
room = RoomModel(
    wall   = wall,
    L      = 1.820, W = 2.730, H = 2.400,
    A_abs  = 2.730 * 2.400,
    ach    = 0.5,
    T_in   = T_IN,
    phi_in0= PHI_IN0,
)

# ══════════════════════════════════════════════════════
# Warm-up
# ══════════════════════════════════════════════════════
print()
wall.warmup(PHI_IN0, weather.T[0], weather.phi[0], dt=DT, n_hours=WARMUP_H)
room.sync_to_wall_with(weather.T[0], weather.phi[0])

# ══════════════════════════════════════════════════════
# メインループ
# ══════════════════════════════════════════════════════
print(f"\n連成シミュレーション開始  Δt={DT:.0f}s  {weather.n}h\n")
print(f"{'h':>4} {'T_ext':>7} {'φ_ext':>6} "
      f"{'φ_room':>8} {'J_wall':>12} {'φ_vbL':>7} {'φ_vbR':>7}")
print(f"{'':>4} {'[°C]':>7} {'[-]':>6} "
      f"{'[-]':>8} {'[g/h]':>12} {'[-]':>7} {'[-]':>7}")
print("-" * 57)

rec_phi_room: list[float] = []
rec_C_room  : list[float] = []
rec_J_wall  : list[float] = []
rec_phi_vbL : list[float] = []
rec_phi_vbR : list[float] = []
snaps_phi: list[np.ndarray] = []
snaps_T  : list[np.ndarray] = []
snaps_t  : list[int]        = []

for s, (Te, phi_e) in enumerate(weather):
    # 壁体を1ステップ解く (室内 φ を境界として渡す)
    J_wall = wall.step(room.phi_room, Te, phi_e, dt=DT)

    # 室内水分収支を更新 (壁面状態は wall.phi[0], wall.T[0] から取得)
    room.step(Te, phi_e, dt=DT)

    # 記録
    rec_phi_room.append(room.phi_room)
    rec_C_room.append(room.C_room * 1000)                    # g/m³
    rec_J_wall.append(J_wall * room.A_abs * 3600 * 1000)     # g/h
    rec_phi_vbL.append(wall.phi_vbL)
    rec_phi_vbR.append(wall.phi_vbR)

    if s % 6 == 0:
        snaps_phi.append(wall.phi)
        snaps_T.append(wall.T)
        snaps_t.append(s)

    if s % 24 == 0:
        print(f"{s:>4} {Te:>7.1f} {phi_e:>6.3f} "
              f"{room.phi_room:>8.4f} "
              f"{J_wall * room.A_abs * 3600 * 1000:>12.2f} "
              f"{wall.phi_vbL:>7.4f} {wall.phi_vbR:>7.4f}")

# ══════════════════════════════════════════════════════
# 可視化
# ══════════════════════════════════════════════════════
n = weather.n
result = SimResult(
    hours    = np.arange(n),
    T_ext    = weather.T,
    phi_ext  = weather.phi,
    phi_room = np.array(rec_phi_room),
    C_room   = np.array(rec_C_room),
    J_wall   = np.array(rec_J_wall),
    phi_vbL  = np.array(rec_phi_vbL),
    phi_vbR  = np.array(rec_phi_vbR),
    snaps_phi= snaps_phi,
    snaps_T  = snaps_T,
    snaps_t  = snaps_t,
)

_title_ts = (
    "Coupled indoor humidity + wall HAM\n"
    "Room: 1820×2730×2400mm  ACH=0.5  "
    "Wall: Sugi|Gypsum|[VB Sd=20m]|GW24K\n"
    "San Francisco Jan.wk1 (EPW)  T_in=20°C (fixed)"
)
_title_wl = (
    "Wall HAM profile (coupled simulation)\n"
    "Sugi 12mm | Gypsum 12.5mm | [VB Sd=20m] | GW24K 105mm\n"
    "San Francisco Jan.wk1  T_in=20°C  Indoor φ evolves dynamically"
)

plot_timeseries(result, phi_in0=PHI_IN0, title=_title_ts,
                save_path=os.path.join(HERE, 'ham1d_coupled.png'))

plot_profiles(result,
              x_cm=wall.centers * 100,
              cmat=wall.cell_materials,
              phi_in0=PHI_IN0,
              target_h=[0, 24, 72, 168],
              title=_title_wl,
              save_path=os.path.join(HERE, 'ham1d_coupled_wall.png'))
