"""
1D Künzel HAM Solver — 多層壁 (EnergyPlus HAMT 方式)
=====================================================
前バージョン (ham1d_energyplus.py) を多層壁に拡張。

変更点:
  - 材料定義を辞書のリストで管理 (LAYERS)
  - 各セルに材料インデックスを付与 (cell_mat[])
  - 物性関数が材料インデックスを受け取る形に統一
  - 材料界面をまたぐセル間でも調和平均が正しく機能

壁構成 (室外→室内):
  [Layer 0] コンクリート    120 mm
  [Layer 1] ミネラルウール  80 mm  (断熱材)
  [Layer 2] 石膏ボード      12 mm

境界条件:
  室外 (left) : φ=0.80, T=30°C (夏季)
  室内 (right): φ=0.50, T=25°C

物性出典: EnergyPlus MoistureMaterials.idf / Annex 24 database
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ══════════════════════════════════════════════════════
# 1. 物理定数
# ══════════════════════════════════════════════════════
hv        = 2_489_000.0
cw_water  = 4_180.0
p_ambient = 101_325.0
T_ref     = 273.15

TOL_T   = 0.002
MAX_ITER = 500

# ══════════════════════════════════════════════════════
# 2. 材料定義リスト LAYERS
#    EnergyPlus では Construction オブジェクトで材料を並べる。
#    ここでは辞書のリストで同じ構造を表現。
#    各材料は独立した物性テーブルを持つ。
# ══════════════════════════════════════════════════════
LAYERS = [

    # ── Layer 0: コンクリート (室外側) ──────────────────
    {
        "name"     : "Concrete",
        "thickness": 0.120,    # [m]
        "rho"      : 2100.0,
        "c"        : 880.0,
        "n_cells"  : 10,
        # 吸着等温線 [[phi, w[kg/m³]]]
        "sorption": np.array([
            [0.00,   0.0], [0.10,   7.0], [0.20,  16.0],
            [0.40,  32.0], [0.60,  50.0], [0.75,  70.0],
            [0.85,  95.0], [0.92, 130.0], [0.97, 165.0],
            [1.00, 200.0],
        ]),
        # 熱伝導率 [[w[kg/m³], kw[W/(m·C)]]]
        "conductivity": np.array([
            [  0.0, 1.13], [ 50.0, 1.30], [100.0, 1.50],
            [150.0, 1.72], [200.0, 1.95],
        ]),
        # 水蒸気拡散抵抗係数 [[w[kg/m³], mu[-]]]
        "mu": np.array([
            [  0.0, 180.0], [ 50.0, 120.0], [100.0,  80.0],
            [150.0,  50.0], [200.0,  30.0],
        ]),
        # 液相輸送係数 [[w[kg/m³], Dw[m²/s]]]
        "Dw": np.array([
            [  0.0, 0.0     ], [ 50.0, 1.0e-11],
            [100.0, 5.0e-11 ], [150.0, 2.0e-10],
            [200.0, 8.0e-10 ],
        ]),
    },

    # ── Layer 1: ミネラルウール (断熱材) ─────────────────
    # 参考: Annex 24 mineral wool, IBP database
    {
        "name"     : "MineralWool",
        "thickness": 0.080,
        "rho"      : 100.0,
        "c"        : 840.0,
        "n_cells"  : 8,
        "sorption": np.array([
            [0.00,  0.0], [0.30,  0.5], [0.50,  1.0],
            [0.70,  2.0], [0.85,  4.0], [0.95,  8.0],
            [1.00, 15.0],
        ]),
        "conductivity": np.array([
            [ 0.0, 0.040], [ 5.0, 0.044], [15.0, 0.050],
        ]),
        # ミネラルウールは多孔質・開放性: mu が小さい
        "mu": np.array([
            [ 0.0, 2.0], [ 5.0, 1.5], [15.0, 1.2],
        ]),
        # 液相輸送は無視 (繊維系断熱材は毛細管圧が非常に弱い)
        "Dw": np.array([
            [ 0.0, 0.0], [15.0, 1.0e-13],
        ]),
    },

    # ── Layer 2: 石膏ボード (室内側) ────────────────────
    # 参考: Annex 24 gypsum board
    {
        "name"     : "GypsumBoard",
        "thickness": 0.012,
        "rho"      : 850.0,
        "c"        : 850.0,
        "n_cells"  : 6,
        "sorption": np.array([
            [0.00,  0.0], [0.25,  2.0], [0.50,  5.0],
            [0.75, 10.0], [0.90, 20.0], [0.97, 40.0],
            [1.00, 60.0],
        ]),
        "conductivity": np.array([
            [ 0.0, 0.20], [20.0, 0.24], [60.0, 0.30],
        ]),
        "mu": np.array([
            [ 0.0, 10.0], [20.0, 7.0], [60.0, 4.0],
        ]),
        "Dw": np.array([
            [ 0.0, 0.0     ], [20.0, 5.0e-12],
            [40.0, 2.0e-11 ], [60.0, 8.0e-11],
        ]),
    },
]

# ══════════════════════════════════════════════════════
# 3. 物性関数 (材料インデックス m を受け取る)
# ══════════════════════════════════════════════════════

def _interp(m, table_key, x):
    """材料 m のテーブルを線形補間"""
    tbl = LAYERS[m][table_key]
    return np.interp(x, tbl[:, 0], tbl[:, 1])

def w_of_phi(m, phi):
    return _interp(m, "sorption", np.clip(phi, 0.0, 1.0))

def dw_dphi_func(m, phi, h=1e-5):
    phi = np.clip(phi, h, 1.0 - h)
    return max((w_of_phi(m, phi + h) - w_of_phi(m, phi - h)) / (2 * h), 1e-6)

def kw_of_w(m, w):
    return _interp(m, "conductivity", w)

def mu_of_w(m, w):
    return max(_interp(m, "mu", w), 1.0)

def Dw_of_w(m, w):
    return max(_interp(m, "Dw", w), 0.0)

def delta_air(T_C):
    """EnergyPlus 式: δ = 2e-7 * T_K^0.81 / p_ambient"""
    return 2e-7 * (T_C + T_ref) ** 0.81 / p_ambient

def p_sat(T_C):
    T_C = np.clip(T_C, -50.0, 100.0)
    return 610.5 * np.exp(17.269 * T_C / (237.3 + T_C))

def dH_dT(m, w):
    """EnergyPlus 式: dH/dT = c*rho + cw*w"""
    return LAYERS[m]["c"] * LAYERS[m]["rho"] + cw_water * w

# ══════════════════════════════════════════════════════
# 4. 多層セル生成
#    各材料を独立に make_cells し、結合。
#    cell_mat[i] = その材料の LAYERS インデックス
# ══════════════════════════════════════════════════════

def make_cells_single(mat_dict):
    """1材料のセル幅・中心・界面座標を生成"""
    L = mat_dict["thickness"]
    N = mat_dict["n_cells"]
    if N == 1:
        return np.array([L]), np.array([L / 2])
    half = N // 2
    r = 1.5
    w0 = L / 2.0 / sum(r**k for k in range(half + N % 2))
    hw = np.array([w0 * r**k for k in range(half)])
    if N % 2 == 0:
        widths = np.concatenate([hw, hw[::-1]])
    else:
        widths = np.concatenate([hw, [w0 * r**half], hw[::-1]])
    faces   = np.concatenate([[0.0], np.cumsum(widths)])
    centers = 0.5 * (faces[:-1] + faces[1:])
    return widths, centers

# 全層を結合
all_widths   = []
all_centers  = []
cell_mat     = []    # cell_mat[i] = 材料インデックス
layer_ranges = []    # layer_ranges[m] = (start_idx, end_idx)

x_offset = 0.0
for m, layer in enumerate(LAYERS):
    widths_m, centers_m = make_cells_single(layer)
    start = len(all_widths)
    all_widths.extend(widths_m.tolist())
    all_centers.extend((centers_m + x_offset).tolist())
    cell_mat.extend([m] * len(widths_m))
    end = len(all_widths)
    layer_ranges.append((start, end))
    x_offset += layer["thickness"]

widths   = np.array(all_widths)
x_center = np.array(all_centers)
cell_mat = np.array(cell_mat, dtype=int)
N        = len(widths)
A        = 1.0

print(f"総セル数: {N}")
for m, (s, e) in enumerate(layer_ranges):
    print(f"  Layer {m} ({LAYERS[m]['name']:12s}): "
          f"cells {s}–{e-1}  "
          f"({LAYERS[m]['thickness']*1000:.0f} mm)")

# ══════════════════════════════════════════════════════
# 5. 初期条件・境界条件
# ══════════════════════════════════════════════════════

T_ext,   T_int   = 30.0, 25.0
phi_ext, phi_int = 0.80, 0.50

phi = np.full(N, 0.50)
T   = np.full(N, 25.0)
phi[0] = phi_ext;  phi[-1] = phi_int
T[0]   = T_ext;    T[-1]   = T_int

# ══════════════════════════════════════════════════════
# 6. タイムステップ設定
# ══════════════════════════════════════════════════════

dt      = 3600.0              # [s] = 1 h
t_end   = 90 * 24 * 3600.0   # 90 日間
n_steps = int(t_end / dt)
out_day = max(1, int(24 * 3600 / dt))   # 1 日ごとに保存

# ══════════════════════════════════════════════════════
# 7. Gauss-Seidel タイムステップ (多層対応)
#
#    単層版との唯一の違い:
#      物性関数の呼び出し時に cell_mat[i], cell_mat[j]
#      を渡すことで、材料ごとの物性テーブルを切り替える。
#    界面 (i と j が異材料) でも調和平均が自動的に
#    両材料の値を結合する。
# ══════════════════════════════════════════════════════

def harmonic(a, b):
    return 2 * a * b / (a + b + 1e-30)

def solve_step(phi, T, dt):
    phi_new = phi.copy()
    T_new   = T.copy()

    for it in range(MAX_ITER):
        T_prev   = T_new.copy()
        phi_prev = phi_new.copy()

        for i in range(1, N - 1):
            mi = cell_mat[i]   # ← セル i の材料インデックス

            # セル i の物性
            w_i   = w_of_phi(mi, phi_new[i])
            dw_i  = dw_dphi_func(mi, phi_new[i])
            kw_i  = kw_of_w(mi, w_i)
            mu_i  = mu_of_w(mi, w_i)
            Dw_i  = Dw_of_w(mi, w_i)
            del_i = delta_air(T_new[i])
            ps_i  = p_sat(T_new[i])

            Chi_i = dH_dT(mi, w_i) * widths[i] * A
            Cw_i  = dw_i           * widths[i] * A

            sum_T_Rh      = 0.0
            sum_inv_Rh    = 0.0
            qv_i          = 0.0
            sum_phi_Rw    = 0.0
            sum_psiphi_Rv = 0.0
            sum_inv_Rw    = 0.0
            sum_psi_Rv    = 0.0

            for j in (i - 1, i + 1):
                mj = cell_mat[j]   # ← セル j の材料インデックス

                x_ij = 0.5 * (widths[i] + widths[j])

                # セル j の物性 (異材料でも同じ関数で取得)
                w_j   = w_of_phi(mj, phi_new[j])
                dw_j  = dw_dphi_func(mj, phi_new[j])
                kw_j  = kw_of_w(mj, w_j)
                mu_j  = mu_of_w(mj, w_j)
                Dw_j  = Dw_of_w(mj, w_j)
                del_j = delta_air(T_new[j])
                ps_j  = p_sat(T_new[j])

                # 界面物性 (調和平均 — 材料が違っても同じ式)
                k_ij   = harmonic(kw_i,  kw_j)
                mu_ij  = harmonic(mu_i,  mu_j)
                del_ij = harmonic(del_i, del_j)
                Dw_ij  = harmonic(Dw_i,  Dw_j)
                dw_ij  = harmonic(dw_i,  dw_j)

                # 抵抗
                Rh_ij  = x_ij / (k_ij * A)
                Rv_ij  = mu_ij * x_ij / (del_ij * A)
                eff_Dw = Dw_ij * dw_ij
                Rw_ij  = x_ij / (eff_Dw * A) if eff_Dw > 1e-20 else 1e30

                # 熱への寄与
                sum_T_Rh   += T_new[j] / Rh_ij
                sum_inv_Rh += 1.0 / Rh_ij
                pv_j = phi_new[j] * ps_j
                pv_i = phi_new[i] * ps_i
                qv_i += hv * (pv_j - pv_i) / Rv_ij

                # 水分への寄与
                sum_phi_Rw    += phi_new[j] / Rw_ij
                sum_psiphi_Rv += phi_new[j] * ps_j / Rv_ij
                sum_inv_Rw    += 1.0 / Rw_ij
                sum_psi_Rv    += ps_i / Rv_ij

            # φ 更新
            num_phi = sum_phi_Rw + sum_psiphi_Rv + Cw_i * phi_new[i] / dt
            den_phi = Cw_i / dt  + sum_inv_Rw    + sum_psi_Rv
            phi_new[i] = np.clip(num_phi / den_phi, 0.01, 0.999)

            # T 更新
            num_T = sum_T_Rh + qv_i + Chi_i * T_new[i] / dt
            den_T = Chi_i / dt + sum_inv_Rh
            T_new[i] = num_T / den_T

        # 境界固定
        phi_new[0] = phi_ext;  phi_new[-1] = phi_int
        T_new[0]   = T_ext;    T_new[-1]   = T_int

        # 収束判定
        err_T   = np.max(np.abs(T_new   - T_prev))
        err_phi = np.max(np.abs(phi_new - phi_prev))
        if err_T < TOL_T and err_phi < 1e-7:
            break

    return phi_new, T_new, it + 1

# ══════════════════════════════════════════════════════
# 8. メインループ
# ══════════════════════════════════════════════════════

snaps_phi, snaps_T, snaps_t = [], [], []

layer_str = " + ".join(
    f"{L['name']}({L['thickness']*1000:.0f}mm)" for L in LAYERS)
print(f"\n壁構成: {layer_str}")
print(f"境界: 左 φ={phi_ext}, T={T_ext}C  /  右 φ={phi_int}, T={T_int}C")
print(f"Δt={dt:.0f}s  期間={t_end/86400:.0f}days  収束判定ΔT<{TOL_T}C\n")
print(f"{'Step':>6}{'Day':>6}{'iter':>6}"
      f"{'phi_min':>9}{'phi_max':>9}{'T_min':>8}{'T_max':>8}")
print("-" * 55)

for s in range(1, n_steps + 1):
    phi, T, n_iter = solve_step(phi, T, dt)
    if s % out_day == 0:
        t_h   = s * dt / 3600.0
        t_day = t_h / 24.0
        snaps_phi.append(phi.copy())
        snaps_T.append(T.copy())
        snaps_t.append(t_day)
        print(f"{s:>6}{t_day:>6.0f}{n_iter:>6}"
              f"{phi[1:-1].min():>9.4f}{phi[1:-1].max():>9.4f}"
              f"{T.min():>8.3f}{T.max():>8.3f}")

# ══════════════════════════════════════════════════════
# 9. 可視化
# ══════════════════════════════════════════════════════

x_cm   = x_center * 100
L_tot  = sum(L["thickness"] for L in LAYERS) * 100   # [cm]
colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(snaps_t)))

# 材料ゾーンの境界 x 座標 [cm]
layer_edges = [0.0]
for L in LAYERS:
    layer_edges.append(layer_edges[-1] + L["thickness"] * 100)

# 材料ゾーンのカラー (薄い背景)
zone_colors = ["#dce8f5", "#fdf3dc", "#dff5e3"]   # 青・橙・緑 (薄)

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax in axes:
    for m, (x0, x1) in enumerate(zip(layer_edges[:-1], layer_edges[1:])):
        ax.axvspan(x0, x1, color=zone_colors[m], alpha=0.5, zorder=0)
    # 材料界面を縦線で
    for xe in layer_edges[1:-1]:
        ax.axvline(xe, color='gray', lw=0.8, ls='--', zorder=1)

for i, (phi_s, T_s, t_day) in enumerate(zip(snaps_phi, snaps_T, snaps_t)):
    w_s = np.array([w_of_phi(cell_mat[k], phi_s[k]) for k in range(N)])
    lbl = f"{t_day:.0f}d"
    axes[0].plot(x_cm, phi_s, color=colors[i], lw=1.3, label=lbl)
    axes[1].plot(x_cm, T_s,   color=colors[i], lw=1.3, label=lbl)
    axes[2].plot(x_cm, w_s,   color=colors[i], lw=1.3, label=lbl)

# 材料凡例パッチ
patches = [mpatches.Patch(color=zone_colors[m], label=LAYERS[m]["name"])
           for m in range(len(LAYERS))]

for ax, lb, ti in zip(
        axes,
        ['phi [-]', 'T [C]', 'w [kg/m3]'],
        ['Relative humidity phi', 'Temperature T', 'Moisture content w']):
    ax.set_xlabel('Depth x [cm]')
    ax.set_ylabel(lb)
    ax.set_title(ti)
    ax.set_xlim(0, L_tot)
    ax.grid(alpha=0.25, zorder=2)
    # 時系列凡例
    ax.legend(fontsize=7, loc='best', ncol=2)

# 材料凡例を最初の軸に追加
axes[0].legend(handles=patches + axes[0].get_lines(),
               labels=[L["name"] for L in LAYERS] +
                      [l.get_label() for l in axes[0].get_lines()],
               fontsize=7, ncol=2)

fig.suptitle(
    "1D Kunzel HAM -- Multi-layer wall (EnergyPlus HAMT)\n"
    f"{layer_str}\n"
    f"Left: phi={phi_ext}, T={T_ext}C  /  Right: phi={phi_int}, T={T_int}C  "
    f"|  dt={dt:.0f}s  |  cells={N}",
    fontsize=9)
plt.tight_layout()
out1 = '/mnt/user-data/outputs/ham1d_multilayer.png'
plt.savefig(out1, dpi=140, bbox_inches='tight')
print(f"\nSaved: {out1}")

# ── セル幅・材料分布 ────────────────────────────
fig2, ax2 = plt.subplots(figsize=(10, 2.8))
bar_colors = [zone_colors[cell_mat[i]] for i in range(N)]
bar_edges  = [zone_colors[cell_mat[i]].replace("f5","88").replace("dc","88").replace("e3","88")
              for i in range(N)]
ax2.bar(x_cm, widths * 1000,
        width=widths * 95,
        color=bar_colors,
        edgecolor='gray', linewidth=0.4)
for xe in layer_edges[1:-1]:
    ax2.axvline(xe, color='gray', lw=1.0, ls='--')
for m, (x0, x1) in enumerate(zip(layer_edges[:-1], layer_edges[1:])):
    ax2.text((x0+x1)/2, ax2.get_ylim()[1] if ax2.get_ylim()[1]>0 else 5,
             LAYERS[m]["name"], ha='center', va='bottom', fontsize=8)
ax2.set_xlabel('Depth x [cm]')
ax2.set_ylabel('Cell width [mm]')
ax2.set_title(f'Cell layout ({N} cells total) -- thin near interfaces')
ax2.grid(alpha=0.3, axis='y')
plt.tight_layout()
out2 = '/mnt/user-data/outputs/ham1d_multilayer_cells.png'
plt.savefig(out2, dpi=140, bbox_inches='tight')
print(f"Saved: {out2}")

import shutil
shutil.copy('/home/claude/ham1d_multilayer.py',
            '/mnt/user-data/outputs/ham1d_multilayer.py')
print("Saved: ham1d_multilayer.py")
