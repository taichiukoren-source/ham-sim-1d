"""
materials.py — 材料物性データと補間関数
========================================

材料物性テーブル (Künzel HAM モデル):
  - 吸着等温線     w(φ)        [kg/m³]
  - 熱伝導率       λ(w)        [W/(m·K)]
  - 水蒸気拡散抵抗 μ(w)        [-]
  - 液相輸送係数   Dw(w)       [m²/s]

使い方:
  from materials import LAYERS, mat_props
  props = mat_props(layer_index, phi, T)
"""

import numpy as np

# ──────────────────────────────────────────────
# 物理定数
# ──────────────────────────────────────────────
HV        = 2_489_000.0   # 水の蒸発潜熱 [J/kg]
CW_WATER  = 4_180.0       # 水の比熱 [J/(kg·K)]
P_AMBIENT = 101_325.0     # 大気圧 [Pa]
T_REF     = 273.15        # 0°C in K
CP_AIR    = 1_006.0       # 空気の比熱 [J/(kg·K)]
RHO_AIR   = 1.2           # 空気の密度 [kg/m³]
LE        = 0.83          # Lewis 数 [-]
RV_WV     = 461.5         # 水蒸気の気体定数 [J/(kg·K)]

# ──────────────────────────────────────────────
# 材料物性テーブル
# ──────────────────────────────────────────────
LAYERS: list[dict] = [
    {   # Layer 0: 杉板 (室内側)
        "name"        : "Sugi",
        "thickness"   : 0.012,    # [m]
        "rho"         : 380.0,    # 乾燥密度 [kg/m³]
        "c"           : 1700.0,   # 乾燥比熱 [J/(kg·K)]
        "n_cells"     : 6,
        "sorption"    : np.array([
            [0.00,   0.0], [0.10,  15.0], [0.30,  35.0],
            [0.50,  55.0], [0.70,  75.0], [0.85, 100.0],
            [0.97, 130.0], [1.00, 145.0]]),
        "conductivity": np.array([
            [  0.0, 0.12], [ 50.0, 0.14],
            [100.0, 0.17], [145.0, 0.20]]),
        "mu"          : np.array([
            [  0.0, 200.0], [ 50.0, 100.0],
            [100.0,  50.0], [145.0,  30.0]]),
        "Dw"          : np.array([
            [  0.0, 0.0  ], [ 50.0, 5e-12],
            [100.0, 2e-11], [145.0, 8e-11]]),
    },
    {   # Layer 1: 石膏ボード
        "name"        : "Gypsum",
        "thickness"   : 0.0125,
        "rho"         : 850.0,
        "c"           : 850.0,
        "n_cells"     : 6,
        "sorption"    : np.array([
            [0.00,  0.0], [0.25,  2.0], [0.50,  5.0],
            [0.75, 10.0], [0.90, 20.0], [0.97, 40.0], [1.00, 60.0]]),
        "conductivity": np.array([
            [ 0.0, 0.20], [20.0, 0.24], [60.0, 0.30]]),
        "mu"          : np.array([
            [ 0.0, 10.0], [20.0,  7.0], [60.0,  4.0]]),
        "Dw"          : np.array([
            [ 0.0, 0.0  ], [20.0, 5e-12],
            [40.0, 2e-11], [60.0, 8e-11]]),
    },
    {   # Layer 2: グラスウール 24K (室外側)
        "name"        : "GW24K",
        "thickness"   : 0.105,
        "rho"         : 24.0,
        "c"           : 840.0,
        "n_cells"     : 8,
        "sorption"    : np.array([
            [0.00, 0.0], [0.30, 0.3], [0.50, 0.6],
            [0.70, 1.2], [0.85, 2.5], [0.95, 5.0], [1.00, 9.0]]),
        "conductivity": np.array([
            [0.0, 0.038], [5.0, 0.042], [9.0, 0.047]]),
        "mu"          : np.array([
            [0.0, 1.1], [5.0, 1.0], [9.0, 1.0]]),
        "Dw"          : np.array([
            [0.0, 0.0], [9.0, 1e-13]]),
    },
]

# ──────────────────────────────────────────────
# 防湿シート (石膏ボード/GW24K 界面)
# ──────────────────────────────────────────────
VB_MU = 100_000.0   # 水蒸気拡散抵抗係数 [-]
VB_D  = 0.0002      # 厚さ [m]  (0.2 mm)
VB_SD = VB_MU * VB_D   # Sd値 = 20 m

# 防湿シートを挟む layer インデックスのペア (indoor_layer, outdoor_layer)
VB_INTERFACE = (1, 2)   # Gypsum / GW24K

# ──────────────────────────────────────────────
# 物性補間関数
# ──────────────────────────────────────────────
def _interp(layer: dict, key: str, x: float) -> float:
    t = layer[key]
    return float(np.interp(x, t[:, 0], t[:, 1]))

def w_of_phi(layer: dict, phi: float) -> float:
    """含水率 w [kg/m³] ← 相対湿度 φ [-]"""
    return _interp(layer, "sorption", float(np.clip(phi, 0.0, 1.0)))

def kw_of_w(layer: dict, w: float) -> float:
    """熱伝導率 λ [W/(m·K)] ← 含水率 w [kg/m³]"""
    return _interp(layer, "conductivity", w)

def mu_of_w(layer: dict, w: float) -> float:
    """水蒸気拡散抵抗係数 μ [-] ← 含水率"""
    return max(_interp(layer, "mu", w), 1.0)

def Dw_of_w(layer: dict, w: float) -> float:
    """液相輸送係数 Dw [m²/s] ← 含水率"""
    return max(_interp(layer, "Dw", w), 0.0)

def dHdT(layer: dict, w: float) -> float:
    """有効熱容量 ρc+cw·w [J/(m³·K)]"""
    return layer["c"] * layer["rho"] + CW_WATER * w

def dw_dphi(layer: dict, phi: float, h: float = 1e-5) -> float:
    """∂w/∂φ [kg/m³] (中心差分)"""
    phi = float(np.clip(phi, h, 1.0 - h))
    return max(
        (w_of_phi(layer, phi + h) - w_of_phi(layer, phi - h)) / (2 * h),
        1e-6,
    )

# ──────────────────────────────────────────────
# 熱力学関数
# ──────────────────────────────────────────────
def p_sat(T: float) -> float:
    """飽和水蒸気圧 [Pa]  (Magnus式, T in °C)"""
    T = float(np.clip(T, -50.0, 100.0))
    return 610.5 * np.exp(17.269 * T / (237.3 + T))

def delta_air(T: float) -> float:
    """空気の水蒸気拡散係数 δ [kg/(m·s·Pa)]  (EnergyPlus式)"""
    return 2e-7 * max(T + T_REF, 1.0) ** 0.81 / P_AMBIENT

def phi_to_C(phi: float, T: float) -> float:
    """相対湿度 φ → 絶対湿度 C [kg/m³]  (状態方程式)"""
    return phi * p_sat(T) / (RV_WV * (T + T_REF))

def C_to_phi(C: float, T: float) -> float:
    """絶対湿度 C [kg/m³] → 相対湿度 φ [-]"""
    return float(np.clip(C * RV_WV * (T + T_REF) / p_sat(T), 0.01, 0.999))

def harmonic_mean(a: float, b: float) -> float:
    """調和平均 (界面物性の補間)"""
    return 2.0 * a * b / (a + b + 1e-30)
