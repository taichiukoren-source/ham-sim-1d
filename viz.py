"""
viz.py — 可視化関数
====================

plot_timeseries(result, save_path)
plot_profiles(result, wall, save_path)
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from dataclasses import dataclass, field
from materials import LAYERS, w_of_phi


# ──────────────────────────────────────────────
# シミュレーション結果のデータクラス
# ──────────────────────────────────────────────
@dataclass
class SimResult:
    """メインループの記録データ。"""
    hours      : np.ndarray          # 時刻 [h]
    T_ext      : np.ndarray          # 室外温度 [°C]
    phi_ext    : np.ndarray          # 室外相対湿度 [-]
    phi_room   : np.ndarray          # 室内相対湿度 [-]
    C_room     : np.ndarray          # 室内絶対湿度 [g/m³]
    J_wall     : np.ndarray          # 壁面フラックス [g/h] (部屋全体)
    phi_vbL    : np.ndarray          # 防湿シート室内側 φ
    phi_vbR    : np.ndarray          # 防湿シート室外側 φ
    snaps_phi  : list[np.ndarray] = field(default_factory=list)
    snaps_T    : list[np.ndarray] = field(default_factory=list)
    snaps_t    : list[int]        = field(default_factory=list)


# ──────────────────────────────────────────────
# 補助: レイヤー背景描画
# ──────────────────────────────────────────────
_LAYER_COLORS = ["#e8d5c0", "#dff5e3", "#dce8f5"]

def _layer_edges():
    edges = [0.0]
    for L in LAYERS:
        edges.append(edges[-1] + L["thickness"] * 100)
    return edges

def _draw_layer_bg(ax, vb_x, alpha=0.25):
    edges = _layer_edges()
    for m, (x0, x1) in enumerate(zip(edges[:-1], edges[1:])):
        ax.axvspan(x0, x1, color=_LAYER_COLORS[m], alpha=alpha, zorder=0)
    for xe in edges[1:-1]:
        ax.axvline(xe, color='#999', lw=0.8, ls='--', zorder=1)
    ax.axvline(vb_x, color='#c0392b', lw=1.5, zorder=5)


# ──────────────────────────────────────────────
# Figure 1: 室内湿度時系列
# ──────────────────────────────────────────────
def plot_timeseries(
    result   : SimResult,
    phi_in0  : float = 0.50,
    title    : str   = "",
    save_path: str   = "ham1d_coupled.png",
) -> None:
    """室内湿度・絶対湿度・壁面フラックスの時系列グラフを保存する。"""
    hours = result.hours
    n     = len(hours)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.subplots_adjust(hspace=0.35, left=0.09, right=0.97, top=0.90, bottom=0.08)

    # ── φ ────────────────────────────────────────
    axes[0].plot(hours, result.phi_ext,  color='#c0392b', lw=1.5,
                 label='Outdoor φ (EPW)')
    axes[0].plot(hours, result.phi_room, color='#2980b9', lw=2.0,
                 label='Indoor φ (simulated)')
    axes[0].axhline(phi_in0, color='#2980b9', lw=0.8, ls=':',
                    label=f'Initial φ={phi_in0}')
    axes[0].set_ylabel('φ [-]', fontsize=9)
    axes[0].set_title('Indoor relative humidity', fontsize=10)
    axes[0].legend(fontsize=8, ncol=3)
    axes[0].grid(alpha=0.3)

    # ── C [g/m³] ─────────────────────────────────
    from materials import phi_to_C as _p2c
    C_ext_arr = np.array([_p2c(result.phi_ext[s], result.T_ext[s]) * 1000
                          for s in range(n)])
    axes[1].plot(hours, C_ext_arr,      color='#c0392b', lw=1.5,
                 label='Outdoor C (EPW)')
    axes[1].plot(hours, result.C_room,  color='#2980b9', lw=2.0,
                 label='Indoor C (simulated)')
    axes[1].set_ylabel('C [g/m³]', fontsize=9)
    axes[1].set_title('Indoor absolute humidity', fontsize=10)
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(alpha=0.3)

    # ── J_wall [g/h] ─────────────────────────────
    Jw = result.J_wall
    axes[2].fill_between(hours, Jw, 0, where=Jw > 0,
                         color='#c0392b', alpha=0.5,
                         label='Wall absorbing (→ indoor φ ↓)')
    axes[2].fill_between(hours, Jw, 0, where=Jw < 0,
                         color='#2980b9', alpha=0.5,
                         label='Wall releasing (→ indoor φ ↑)')
    axes[2].axhline(0, color='k', lw=0.8)
    axes[2].set_ylabel('J·A [g/h]', fontsize=9)
    axes[2].set_xlabel('Time [h]', fontsize=9)
    axes[2].set_title('Moisture flux: wall ↔ room  (positive = wall absorbs)',
                      fontsize=10)
    axes[2].legend(fontsize=8, ncol=2)
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xlim(0, n)
        for d in range(1, n // 24 + 1):
            ax.axvline(d * 24, color='#ccc', lw=0.5, ls='--')
        ax.tick_params(labelsize=8)

    fig.suptitle(title or "Coupled indoor humidity + wall HAM", fontsize=9)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)


# ──────────────────────────────────────────────
# Figure 2: 壁体内プロファイル
# ──────────────────────────────────────────────
def plot_profiles(
    result   : SimResult,
    x_cm     : np.ndarray,
    cmat     : np.ndarray,
    phi_in0  : float = 0.50,
    target_h : list[int] = None,
    title    : str   = "",
    save_path: str   = "ham1d_coupled_wall.png",
) -> None:
    """壁体内の φ・T・w プロファイルを時刻別に描画して保存する。"""
    if target_h is None:
        target_h = [0, 24, 72, 168]

    L_tot       = x_cm[-1]
    layer_edges = _layer_edges()
    vb_x        = layer_edges[2]   # Gypsum/GW 界面

    # スナップショット選択
    sel = []
    for th in target_h:
        idx = min(range(len(result.snaps_t)),
                  key=lambda k: abs(result.snaps_t[k] - th))
        if idx not in sel:
            sel.append(idx)
    clrs = plt.cm.viridis(np.linspace(0.1, 0.9, len(sel)))

    fig = plt.figure(figsize=(13, 7.5))
    gs  = gridspec.GridSpec(2, 3, figure=fig,
                             height_ratios=[1, 8],
                             hspace=0.06, wspace=0.38,
                             left=0.07, right=0.97,
                             bottom=0.18, top=0.88)
    la_names = [L["name"] for L in LAYERS]

    # ── 材料ラベル行 ──────────────────────────────
    for c in range(3):
        ax = fig.add_subplot(gs[0, c])
        ax.set_xlim(0, L_tot); ax.axis('off')
        for m, (x0, x1) in enumerate(zip(layer_edges[:-1], layer_edges[1:])):
            ax.axvspan(x0, x1, color=_LAYER_COLORS[m], alpha=0.6)
            if m > 0:
                ax.axvline(x0, color='#999', lw=0.8, ls='--')
            ax.text((x0 + x1) / 2, 0.5, la_names[m],
                    ha='center', va='center', fontsize=8,
                    transform=ax.get_xaxis_transform(), color='#333')
        ax.axvline(vb_x, color='#c0392b', lw=2.0)

    # ── プロファイルパネル ────────────────────────
    axs = [fig.add_subplot(gs[1, c]) for c in range(3)]
    for ax in axs:
        _draw_layer_bg(ax, vb_x)

    lh = []
    for ci, (si, th) in enumerate(zip(sel, target_h)):
        ps_  = result.snaps_phi[si]
        Ts_  = result.snaps_T[si]
        ws_  = np.array([w_of_phi(LAYERS[cmat[k]], ps_[k])
                         for k in range(len(cmat))])
        phi_r = (result.phi_room[min(th, len(result.phi_room) - 1)]
                 if th > 0 else phi_in0)

        l0, = axs[0].plot(x_cm, ps_, color=clrs[ci], lw=1.8,
                          label=f"{th}h")
        axs[0].plot(-0.3, phi_r, marker='o', color=clrs[ci], ms=6, zorder=5)
        axs[1].plot(x_cm, Ts_,   color=clrs[ci], lw=1.8)
        axs[2].plot(x_cm, ws_,   color=clrs[ci], lw=1.8)
        lh.append(l0)

    axs[0].annotate(
        '← indoor φ', xy=(-0.3, phi_in0),
        xytext=(0.8, phi_in0 + 0.05), fontsize=7, color='#555',
        arrowprops=dict(arrowstyle='-', color='#aaa', lw=0.8))

    for ax, lb, ti in zip(
        axs,
        ['$\\phi$ [-]', 'T [°C]', 'w [kg/m³]'],
        ['Relative humidity', 'Temperature T', 'Moisture content w'],
    ):
        ax.set_xlabel('Depth x [cm]', fontsize=9)
        ax.set_ylabel(lb, fontsize=9)
        ax.set_title(ti, fontsize=10, pad=6)
        ax.set_xlim(-0.5, L_tot)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)

    fig.legend(handles=lh,
               labels=[f"{t}h" for t in target_h],
               loc='lower center', ncol=len(sel),
               fontsize=9, frameon=True,
               title='Time  (red line = VB)', title_fontsize=8,
               bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(title or "Wall HAM profile (coupled simulation)",
                 fontsize=8.5, y=0.995)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close(fig)
