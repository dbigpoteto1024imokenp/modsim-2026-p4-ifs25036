"""
Modul Praktikum 4 – Continuous Simulation
Studi Kasus: Sistem Tangki Air (Water Tank) Asrama
=========================================================
UC-1  Berapa lama waktu mengisi tangki hingga penuh?
UC-2  Berapa lama waktu mengosongkan tangki?
UC-3  Bagaimana profil ketinggian air berubah terhadap waktu?
UC-4  Bagaimana jika pengisian dan pengosongan terjadi bersamaan?
UC-5  Bagaimana menentukan ukuran tangki optimal?
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Simulasi Tangki Air – MODSIM P4",
    page_icon="🚰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header{font-size:2rem;color:#1E3A8A;text-align:center;font-weight:700;margin-bottom:.4rem}
.sub-header {font-size:1.3rem;color:#2563EB;font-weight:600;border-bottom:2px solid #BFDBFE;padding-bottom:.3rem;margin-top:1.4rem}
.info-box   {background:#EFF6FF;padding:.9rem 1rem;border-radius:8px;border-left:5px solid #3B82F6;margin-bottom:.8rem;font-size:.93rem}
.warn-box   {background:#FFF7ED;padding:.9rem 1rem;border-radius:8px;border-left:5px solid #F97316;margin-bottom:.8rem;font-size:.93rem}
.metric-card{background:linear-gradient(135deg,#1E3A8A,#3B82F6);color:#fff;padding:.9rem;border-radius:10px;text-align:center}
.metric-card h3{font-size:1.7rem;margin:0}.metric-card p{font-size:.8rem;margin:0;opacity:.9}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 2. MODEL FISIKA – TANGKI AIR
# ============================================================
@dataclass
class TankConfig:
    """Parameter tangki air silinder"""
    # Dimensi tangki
    diameter:      float = 2.0    # m
    height:        float = 3.0    # m
    # Pipa inlet
    inlet_diameter:  float = 0.05  # m
    inlet_pressure:  float = 2.0   # bar (tekanan suplai)
    # Pipa outlet
    outlet_diameter: float = 0.04  # m
    outlet_height:   float = 0.0   # m (dari dasar)
    # Kondisi awal
    initial_level:   float = 0.0   # m
    # Kebutuhan air
    daily_demand_m3: float = 50.0  # m³/hari
    # Jumlah penghuni
    num_residents:   int   = 200

    # Dihitung otomatis
    cross_section: float = field(init=False, default=0.0)
    volume_total:  float = field(init=False, default=0.0)

    def __post_init__(self):
        self.cross_section = np.pi * (self.diameter / 2) ** 2
        self.volume_total  = self.cross_section * self.height

    @property
    def radius(self):
        return self.diameter / 2


class WaterTankPhysics:
    """Model fisika tangki air menggunakan persamaan Torricelli & kontinuitas"""

    g = 9.81   # m/s²
    Cd = 0.62  # koefisien discharge (orifice)

    def __init__(self, cfg: TankConfig):
        self.cfg = cfg
        self.A_tank    = cfg.cross_section
        self.A_inlet   = np.pi * (cfg.inlet_diameter  / 2) ** 2
        self.A_outlet  = np.pi * (cfg.outlet_diameter / 2) ** 2

    def inlet_velocity(self) -> float:
        """Kecepatan aliran masuk berdasarkan tekanan suplai (m/s)"""
        P_Pa = self.cfg.inlet_pressure * 1e5   # bar → Pa
        return self.Cd * np.sqrt(2 * P_Pa / 1000)   # ρ_air ≈ 1000 kg/m³

    def inlet_flowrate(self) -> float:
        """Debit inlet (m³/s)"""
        return self.A_inlet * self.inlet_velocity()

    def outlet_flowrate(self, h: float) -> float:
        """Debit outlet via Torricelli: Q = Cd·A·√(2g·Δh)"""
        delta_h = max(h - self.cfg.outlet_height, 0.0)
        return self.Cd * self.A_outlet * np.sqrt(2 * self.g * delta_h) if delta_h > 0 else 0.0

    # ── ODE systems ──────────────────────────────────────────
    def ode_fill_only(self, t, y):
        """dh/dt saat hanya pengisian (outlet tertutup)"""
        h = float(y[0])
        if h >= self.cfg.height:
            return [0.0]
        Q_in = self.inlet_flowrate()
        return [Q_in / self.A_tank]

    def ode_drain_only(self, t, y):
        """dh/dt saat hanya pengosongan (inlet tertutup)"""
        h = float(y[0])
        if h <= self.cfg.outlet_height:
            return [0.0]
        Q_out = self.outlet_flowrate(h)
        return [-Q_out / self.A_tank]

    def ode_combined(self, t, y):
        """dh/dt saat inlet dan outlet aktif bersamaan"""
        h = float(y[0])
        h_clamp = np.clip(h, 0.0, self.cfg.height)
        Q_in  = self.inlet_flowrate() if h_clamp < self.cfg.height else 0.0
        Q_out = self.outlet_flowrate(h_clamp)
        dhdt  = (Q_in - Q_out) / self.A_tank
        if h_clamp <= 0.0 and dhdt < 0:
            dhdt = 0.0
        if h_clamp >= self.cfg.height and dhdt > 0:
            dhdt = 0.0
        return [dhdt]

    # ── Events ───────────────────────────────────────────────
    def event_full(self, t, y):
        return y[0] - self.cfg.height
    event_full.terminal  = True
    event_full.direction = 1

    def event_empty(self, t, y):
        return y[0] - self.cfg.outlet_height
    event_empty.terminal  = True
    event_empty.direction = -1


# ============================================================
# 3. FUNGSI SIMULASI
# ============================================================
def run_simulation(physics: WaterTankPhysics, mode: str,
                   t_max_min: float = 120.0, n_points: int = 2000):
    """
    mode: 'fill' | 'drain' | 'combined'
    Returns: (t_arr_min, h_arr, Q_in_arr, Q_out_arr, t_event_min)
    """
    cfg   = physics.cfg
    t_max = t_max_min * 60  # detik
    t_eval = np.linspace(0, t_max, n_points)

    if mode == 'fill':
        y0     = [cfg.initial_level]
        ode_fn = physics.ode_fill_only
        events = [physics.event_full]
        h0_label = cfg.initial_level
    elif mode == 'drain':
        y0     = [cfg.height]          # mulai penuh
        ode_fn = physics.ode_drain_only
        events = [physics.event_empty]
        h0_label = cfg.height
    else:  # combined
        y0     = [cfg.initial_level]
        ode_fn = physics.ode_combined
        events = []
        h0_label = cfg.initial_level

    sol = solve_ivp(ode_fn, [0, t_max], y0, method='RK45',
                    t_eval=t_eval, events=events if events else None,
                    max_step=10, rtol=1e-6, atol=1e-8)

    t_min = sol.t / 60
    h     = np.clip(sol.y[0], 0.0, cfg.height)

    # Flow rates
    if mode == 'fill':
        Q_in  = np.where(h < cfg.height, physics.inlet_flowrate(), 0.0)
        Q_out = np.zeros_like(h)
    elif mode == 'drain':
        Q_in  = np.zeros_like(h)
        Q_out = np.array([physics.outlet_flowrate(hi) for hi in h])
    else:
        Q_in  = np.where(h < cfg.height, physics.inlet_flowrate(), 0.0)
        Q_out = np.array([physics.outlet_flowrate(hi) for hi in h])

    # Event time
    t_event = None
    if events and sol.t_events and len(sol.t_events[0]) > 0:
        t_event = sol.t_events[0][0] / 60

    return t_min, h, Q_in, Q_out, t_event


# ============================================================
# 4. OPTIMASI UKURAN TANGKI (UC-5)
# ============================================================
def optimize_tank(daily_demand_m3: float, num_residents: int,
                  safety_factor: float = 1.5,
                  refill_hours: float = 6.0,
                  height_options=None):
    """
    Cari diameter & tinggi optimal untuk memenuhi kebutuhan.
    Returns: DataFrame ringkasan
    """
    if height_options is None:
        height_options = [2.0, 2.5, 3.0, 3.5, 4.0]

    demand_per_person = daily_demand_m3 / max(num_residents, 1)
    required_volume   = daily_demand_m3 * safety_factor

    rows = []
    for H in height_options:
        # Volume yg dibutuhkan → diameter
        A_needed = required_volume / H
        D        = 2 * np.sqrt(A_needed / np.pi)
        A_actual = np.pi * (D / 2) ** 2
        V_actual = A_actual * H

        # Estimasi lama pengisian (inlet Ø 5 cm, P 2 bar)
        A_inlet   = np.pi * (0.025) ** 2
        v_inlet   = 0.62 * np.sqrt(2 * 2e5 / 1000)
        Q_in      = A_inlet * v_inlet
        fill_time = (V_actual / Q_in) / 3600  # jam

        # Lama pengosongan (outlet Ø 4 cm)
        A_outlet  = np.pi * (0.02) ** 2
        g         = 9.81
        # Pakai rumus analitik Torricelli: t = (2A_tank/Cd·A_out·√(2g)) * √h
        # t_drain = (2·A_tank/(Cd·A_out·√(2g))) · (√H - √0)
        Cd       = 0.62
        t_drain  = (2 * A_actual / (Cd * A_outlet * np.sqrt(2 * g))) * np.sqrt(H) / 3600

        rows.append({
            "Tinggi (m)":     H,
            "Diameter (m)":   round(D, 2),
            "Volume (m³)":    round(V_actual, 1),
            "Lama Isi (jam)": round(fill_time, 2),
            "Lama Kosong (jam)": round(t_drain, 2),
            "Kapasitas/orang (L)": round(V_actual * 1000 / num_residents, 1),
            "Memenuhi Kebutuhan": "✅" if V_actual >= required_volume else "❌"
        })

    return pd.DataFrame(rows), required_volume, demand_per_person


# ============================================================
# 5. HELPER PLOTS
# ============================================================
def make_level_plot(t, h, cfg: TankConfig, title: str, Q_in=None, Q_out=None):
    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=(title, "Debit Aliran (m³/s)"),
                        row_heights=[0.65, 0.35],
                        shared_xaxes=True)

    # Level
    fig.add_trace(go.Scatter(x=t, y=h, mode='lines',
                             name='Ketinggian Air',
                             line=dict(color='royalblue', width=2.5),
                             fill='tozeroy',
                             fillcolor='rgba(147,197,253,0.3)'), row=1, col=1)
    fig.add_hline(y=cfg.height, line_dash='dash', line_color='green',
                  annotation_text=f'Penuh ({cfg.height} m)', row=1, col=1)
    if cfg.outlet_height > 0:
        fig.add_hline(y=cfg.outlet_height, line_dash='dot', line_color='orange',
                      annotation_text=f'Outlet ({cfg.outlet_height} m)', row=1, col=1)

    # Flows
    if Q_in is not None:
        fig.add_trace(go.Scatter(x=t, y=Q_in*1000, mode='lines',
                                 name='Debit Masuk (L/s)',
                                 line=dict(color='green', width=1.8)), row=2, col=1)
    if Q_out is not None:
        fig.add_trace(go.Scatter(x=t, y=Q_out*1000, mode='lines',
                                 name='Debit Keluar (L/s)',
                                 line=dict(color='tomato', width=1.8,
                                           dash='dash')), row=2, col=1)

    fig.update_yaxes(title_text='Ketinggian (m)', row=1, col=1)
    fig.update_yaxes(title_text='Debit (L/s)', row=2, col=1)
    fig.update_xaxes(title_text='Waktu (menit)', row=2, col=1)
    fig.update_layout(height=480, legend=dict(orientation='h', y=1.08),
                      margin=dict(t=60, b=40))
    return fig


# ============================================================
# 6. SIDEBAR
# ============================================================
st.markdown('<h1 class="main-header">🚰 Simulasi Tangki Air Asrama<br><span style="font-size:.7em">Continuous Simulation – MODSIM P4</span></h1>',
            unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
<b>Studi Kasus:</b> Sistem distribusi air di asrama menggunakan tangki (water tank) silinder.
Air diisi melalui pipa inlet bertekanan dan dikosongkan melalui pipa outlet untuk memenuhi
kebutuhan penghuni. Simulasi menggunakan ODE kontinu (Torricelli + persamaan kontinuitas).
</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Parameter Tangki")

    st.markdown("### 📐 Dimensi Tangki")
    diameter = st.slider("Diameter (m)",    0.5, 5.0, 2.0, 0.1)
    height   = st.slider("Tinggi (m)",      1.0, 6.0, 3.0, 0.1)

    st.markdown("### 🔵 Pipa Inlet")
    inlet_d  = st.slider("Diameter Inlet (cm)",   2, 15, 5, 1) / 100
    inlet_p  = st.slider("Tekanan Suplai (bar)",  0.5, 5.0, 2.0, 0.1)

    st.markdown("### 🔴 Pipa Outlet")
    outlet_d = st.slider("Diameter Outlet (cm)",  1, 12, 4, 1) / 100
    outlet_h = st.slider("Tinggi Outlet dr Dasar (m)", 0.0, 1.0, 0.0, 0.05)

    st.markdown("### 🏠 Kebutuhan")
    residents    = st.slider("Jumlah Penghuni", 50, 1000, 200, 10)
    daily_demand = st.slider("Kebutuhan Air (m³/hari)", 5.0, 200.0, 50.0, 5.0)
    init_level   = st.slider("Level Awal (m)", 0.0, float(height), 0.0, 0.05)

    st.markdown("### ⏱️ Waktu Simulasi")
    t_max = st.slider("Durasi Simulasi (menit)", 10, 360, 120, 10)

    st.markdown("---")
    run_btn = st.button("🚀 Jalankan Semua Simulasi", type="primary",
                        use_container_width=True)

# Build config + physics
cfg = TankConfig(
    diameter=diameter, height=height,
    inlet_diameter=inlet_d, inlet_pressure=inlet_p,
    outlet_diameter=outlet_d, outlet_height=outlet_h,
    initial_level=init_level,
    daily_demand_m3=daily_demand, num_residents=residents
)
physics = WaterTankPhysics(cfg)

# ============================================================
# 7. SESSION STATE & RUN
# ============================================================
for key in ['sim_fill', 'sim_drain', 'sim_combined', 'opt_df']:
    if key not in st.session_state:
        st.session_state[key] = None

if run_btn:
    with st.spinner("Menjalankan simulasi..."):
        st.session_state['sim_fill']     = run_simulation(physics, 'fill',     t_max)
        st.session_state['sim_drain']    = run_simulation(physics, 'drain',    t_max)
        st.session_state['sim_combined'] = run_simulation(physics, 'combined', t_max)
        opt_df, req_vol, dperson = optimize_tank(daily_demand, residents)
        st.session_state['opt_df']      = (opt_df, req_vol, dperson)
    st.success("✅ Simulasi selesai!")

# ============================================================
# 8. TAMPILKAN HASIL
# ============================================================
if st.session_state['sim_fill'] is not None:
    t_f, h_f, Qi_f, Qo_f, te_f = st.session_state['sim_fill']
    t_d, h_d, Qi_d, Qo_d, te_d = st.session_state['sim_drain']
    t_c, h_c, Qi_c, Qo_c, te_c = st.session_state['sim_combined']
    opt_df, req_vol, dperson     = st.session_state['opt_df']

    Q_in_val  = physics.inlet_flowrate()
    Q_out_ref = physics.outlet_flowrate(cfg.height)

    # ── METRIC CARDS ───────────────────────────────────────────
    st.markdown('<h2 class="sub-header">📊 Ringkasan Utama</h2>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in [
        (c1, "Volume Tangki",   f"{cfg.volume_total:.1f} m³"),
        (c2, "Debit Inlet",     f"{Q_in_val*1000:.2f} L/s"),
        (c3, "Debit Outlet Max",f"{Q_out_ref*1000:.2f} L/s"),
        (c4, "Luas Penampang",  f"{cfg.cross_section:.2f} m²"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <h3>{val}</h3><p>{label}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── UC-1: LAMA PENGISIAN ────────────────────────────────────
    st.markdown('<h2 class="sub-header">🔵 UC-1 · Waktu Mengisi Tangki Hingga Penuh</h2>',
                unsafe_allow_html=True)

    t_fill_label = f"{te_f:.2f} menit" if te_f else f"> {t_max} menit (belum penuh)"
    h_achieved   = h_f[-1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Waktu Pengisian", t_fill_label)
    c2.metric("Level Akhir",    f"{h_achieved:.2f} m / {cfg.height} m")
    c3.metric("Volume Terisi",  f"{h_achieved * cfg.cross_section:.2f} m³")

    st.plotly_chart(make_level_plot(t_f, h_f, cfg,
                    "UC-1 · Profil Pengisian Tangki", Q_in=Qi_f),
                    use_container_width=True)

    with st.expander("📋 Penjelasan UC-1"):
        fill_rate = Q_in_val * cfg.cross_section  # dh/dt m/s
        st.markdown(f"""
        **Model:** Persamaan kontinuitas — dh/dt = Q_in / A_tangki

        | Parameter | Nilai |
        |-----------|-------|
        | Debit masuk (Q_in) | {Q_in_val*1000:.3f} L/s = {Q_in_val*60000:.1f} L/menit |
        | Kecepatan naik permukaan | {fill_rate*100:.3f} cm/s |
        | Volume harus diisi | {(cfg.height - cfg.initial_level)*cfg.cross_section:.2f} m³ |
        | Waktu teoritis | {(cfg.height - cfg.initial_level)*cfg.cross_section/Q_in_val/60:.2f} menit |
        """)

    # ── UC-2: LAMA PENGOSONGAN ──────────────────────────────────
    st.markdown('<h2 class="sub-header">🔴 UC-2 · Waktu Mengosongkan Tangki</h2>',
                unsafe_allow_html=True)

    t_drain_label = f"{te_d:.2f} menit" if te_d else f"> {t_max} menit (belum kosong)"

    c1, c2, c3 = st.columns(3)
    c1.metric("Waktu Pengosongan", t_drain_label)
    c2.metric("Level Awal", f"{cfg.height:.2f} m (penuh)")
    c3.metric("Level Outlet", f"{cfg.outlet_height:.2f} m")

    st.plotly_chart(make_level_plot(t_d, h_d, cfg,
                    "UC-2 · Profil Pengosongan Tangki", Q_out=Qo_d),
                    use_container_width=True)

    with st.expander("📋 Penjelasan UC-2"):
        st.markdown(f"""
        **Model:** Persamaan Torricelli — Q_out = Cd · A_out · √(2g·h)

        | Parameter | Nilai |
        |-----------|-------|
        | Koefisien discharge Cd | {physics.Cd} |
        | Area pipa outlet | {physics.A_outlet*10000:.2f} cm² |
        | Debit outlet saat penuh | {Q_out_ref*1000:.3f} L/s |
        | Debit outlet berkurang seiring h turun | ✅ (non-linear) |
        """)

    # ── UC-3: PROFIL KETINGGIAN ─────────────────────────────────
    st.markdown('<h2 class="sub-header">📈 UC-3 · Profil Ketinggian Air terhadap Waktu</h2>',
                unsafe_allow_html=True)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=t_f, y=h_f, name='Pengisian saja',
                              line=dict(color='royalblue', width=2.5)))
    fig3.add_trace(go.Scatter(x=t_d, y=h_d, name='Pengosongan saja',
                              line=dict(color='tomato', width=2.5, dash='dash')))
    fig3.add_trace(go.Scatter(x=t_c, y=h_c, name='Bersamaan (isi+kosong)',
                              line=dict(color='green', width=2.5, dash='dot')))
    fig3.add_hline(y=cfg.height, line_dash='longdash', line_color='gray',
                   annotation_text='Kapasitas penuh')
    fig3.update_layout(
        title="Perbandingan Profil Ketinggian – 3 Skenario",
        xaxis_title="Waktu (menit)",
        yaxis_title="Ketinggian Air (m)",
        height=460,
        legend=dict(orientation='h', y=1.08)
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Volume & persentase
    vol_f = h_f * cfg.cross_section
    vol_d = h_d * cfg.cross_section
    vol_c = h_c * cfg.cross_section

    fig3b = go.Figure()
    fig3b.add_trace(go.Scatter(x=t_f, y=vol_f / cfg.volume_total * 100,
                               name='Pengisian', line=dict(color='royalblue')))
    fig3b.add_trace(go.Scatter(x=t_d, y=vol_d / cfg.volume_total * 100,
                               name='Pengosongan', line=dict(color='tomato', dash='dash')))
    fig3b.add_trace(go.Scatter(x=t_c, y=vol_c / cfg.volume_total * 100,
                               name='Bersamaan', line=dict(color='green', dash='dot')))
    fig3b.add_hline(y=100, line_dash='dash', line_color='gray')
    fig3b.update_layout(title="Persentase Volume Tangki (%)",
                        xaxis_title="Waktu (menit)",
                        yaxis_title="Volume Terisi (%)",
                        height=360,
                        legend=dict(orientation='h', y=1.08))
    st.plotly_chart(fig3b, use_container_width=True)

    # Rate perubahan
    with st.expander("📐 Analisis Laju Perubahan Ketinggian"):
        dh_dt_fill  = np.gradient(h_f, t_f * 60)  # m/s
        dh_dt_drain = np.gradient(h_d, t_d * 60)
        dh_dt_comb  = np.gradient(h_c, t_c * 60)

        fig3c = go.Figure()
        fig3c.add_trace(go.Scatter(x=t_f, y=dh_dt_fill  * 100,
                                   name='Laju Isi (cm/s)',  line=dict(color='royalblue')))
        fig3c.add_trace(go.Scatter(x=t_d, y=dh_dt_drain * 100,
                                   name='Laju Kosong (cm/s)', line=dict(color='tomato',
                                   dash='dash')))
        fig3c.add_trace(go.Scatter(x=t_c, y=dh_dt_comb  * 100,
                                   name='Bersamaan (cm/s)', line=dict(color='green',
                                   dash='dot')))
        fig3c.add_hline(y=0, line_color='black', line_width=1)
        fig3c.update_layout(title="Laju Perubahan Ketinggian dh/dt",
                            xaxis_title="Waktu (menit)",
                            yaxis_title="dh/dt (cm/s)", height=360,
                            legend=dict(orientation='h', y=1.08))
        st.plotly_chart(fig3c, use_container_width=True)

    # ── UC-4: PENGISIAN & PENGOSONGAN BERSAMAAN ─────────────────
    st.markdown('<h2 class="sub-header">⚡ UC-4 · Pengisian & Pengosongan Bersamaan</h2>',
                unsafe_allow_html=True)

    # Cari steady-state level
    h_ss = ((physics.Cd * physics.A_outlet) ** 2 * 2 * physics.g) / \
           (physics.inlet_flowrate() / physics.A_outlet / physics.Cd) ** 2 \
           if Q_out_ref > 0 else cfg.height
    # Numerik: steady state di mana dh/dt ≈ 0
    # Q_in = Q_out → Cd·A_out·√(2g·h_ss) = Q_in
    Q_in_val2 = physics.inlet_flowrate()
    if physics.A_outlet > 0 and physics.Cd > 0:
        h_steady = (Q_in_val2 / (physics.Cd * physics.A_outlet)) ** 2 / (2 * physics.g)
    else:
        h_steady = cfg.height
    h_steady = min(h_steady, cfg.height)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Debit Masuk",    f"{Q_in_val2*1000:.3f} L/s")
    c2.metric("Debit Keluar @ Penuh", f"{Q_out_ref*1000:.3f} L/s")
    net_flow = Q_in_val2 - Q_out_ref
    net_label = "Naik ▲" if net_flow > 0 else "Turun ▼" if net_flow < 0 else "Steady"
    c3.metric("Net Flow", f"{net_flow*1000:.3f} L/s", delta=net_label,
              delta_color="normal" if net_flow >= 0 else "inverse")
    c4.metric("Level Steady-State", f"{h_steady:.2f} m")

    st.plotly_chart(make_level_plot(t_c, h_c, cfg,
                    "UC-4 · Profil Ketinggian – Pengisian & Pengosongan Bersamaan",
                    Q_in=Qi_c, Q_out=Qo_c),
                    use_container_width=True)

    with st.expander("📋 Analisis Keseimbangan Debit"):
        net_q = Qi_c - Qo_c
        fig4b = go.Figure()
        fig4b.add_trace(go.Scatter(x=t_c, y=Qi_c*1000, name='Q masuk (L/s)',
                                   fill='tozeroy', fillcolor='rgba(59,130,246,.15)',
                                   line=dict(color='blue')))
        fig4b.add_trace(go.Scatter(x=t_c, y=Qo_c*1000, name='Q keluar (L/s)',
                                   fill='tozeroy', fillcolor='rgba(239,68,68,.15)',
                                   line=dict(color='red', dash='dash')))
        fig4b.add_trace(go.Scatter(x=t_c, y=net_q*1000, name='Net Q (L/s)',
                                   line=dict(color='green', width=2)))
        fig4b.add_hline(y=0, line_color='black', line_width=1)
        fig4b.update_layout(title="Debit Masuk vs Keluar",
                            xaxis_title="Waktu (menit)",
                            yaxis_title="Debit (L/s)", height=360,
                            legend=dict(orientation='h', y=1.08))
        st.plotly_chart(fig4b, use_container_width=True)

        if net_flow > 0:
            st.markdown(f"""
            <div class="info-box">
            ✅ <b>Debit masuk > Debit keluar</b>: tangki akan terus terisi hingga penuh.<br>
            Level steady-state teoritis: <b>{h_steady:.2f} m</b> (tangki penuh → overflow)
            </div>""", unsafe_allow_html=True)
        elif net_flow < 0:
            st.markdown(f"""
            <div class="warn-box">
            ⚠️ <b>Debit keluar > Debit masuk</b>: tangki akan terus mengosong.<br>
            Perbesar diameter inlet atau tingkatkan tekanan suplai!
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="info-box">
            ⚖️ <b>Debit masuk ≈ Debit keluar</b>: sistem dalam keseimbangan di level <b>{h_steady:.2f} m</b>.
            </div>""", unsafe_allow_html=True)

    # ── UC-5: UKURAN TANGKI OPTIMAL ────────────────────────────
    st.markdown('<h2 class="sub-header">🏗️ UC-5 · Penentuan Ukuran Tangki Optimal</h2>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-box">
    <b>Kebutuhan:</b> {residents} penghuni × {daily_demand/residents*1000:.1f} L/orang/hari
    = <b>{daily_demand:.0f} m³/hari</b><br>
    Volume minimum (safety factor 1.5×): <b>{req_vol:.1f} m³</b>
    </div>""", unsafe_allow_html=True)

    st.dataframe(opt_df.style.applymap(
        lambda v: "background-color:#D1FAE5" if v == "✅" else
                  "background-color:#FEE2E2" if v == "❌" else "",
        subset=["Memenuhi Kebutuhan"]
    ), use_container_width=True)

    # Visualisasi perbandingan dimensi tangki
    fig5a = make_subplots(rows=1, cols=2,
                          subplot_titles=("Diameter vs Tinggi", "Volume Tangki (m³)"))
    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']
    for i, row in opt_df.iterrows():
        meets = row["Memenuhi Kebutuhan"] == "✅"
        clr   = colors[i % len(colors)]
        fig5a.add_trace(go.Bar(
            name=f"H={row['Tinggi (m)']}m",
            x=[f"H={row['Tinggi (m)']}m"],
            y=[row['Diameter (m)']],
            marker_color=clr,
            text=[f"Ø{row['Diameter (m)']}m"],
            textposition='auto',
            showlegend=False
        ), row=1, col=1)
        fig5a.add_trace(go.Bar(
            name=f"H={row['Tinggi (m)']}m – {'OK' if meets else 'Kurang'}",
            x=[f"H={row['Tinggi (m)']}m"],
            y=[row['Volume (m³)']],
            marker_color=clr if meets else 'lightcoral',
            text=[f"{row['Volume (m³)']} m³"],
            textposition='auto',
        ), row=1, col=2)
    fig5a.add_hline(y=req_vol, line_dash='dash', line_color='red',
                   annotation_text=f'Vol. min {req_vol:.1f} m³', row=1, col=2)
    fig5a.update_yaxes(title_text='Diameter (m)', row=1, col=1)
    fig5a.update_yaxes(title_text='Volume (m³)',  row=1, col=2)
    fig5a.update_layout(height=380, showlegend=True,
                        legend=dict(orientation='h', y=-0.2))
    st.plotly_chart(fig5a, use_container_width=True)

    # Waktu isi & kosong per pilihan dimensi
    fig5b = go.Figure()
    fig5b.add_trace(go.Bar(
        name='Lama Isi (jam)',
        x=[f"H={r['Tinggi (m)']}m" for _, r in opt_df.iterrows()],
        y=opt_df['Lama Isi (jam)'],
        marker_color='royalblue',
        text=opt_df['Lama Isi (jam)'].round(2),
        textposition='auto'
    ))
    fig5b.add_trace(go.Bar(
        name='Lama Kosong (jam)',
        x=[f"H={r['Tinggi (m)']}m" for _, r in opt_df.iterrows()],
        y=opt_df['Lama Kosong (jam)'],
        marker_color='tomato',
        text=opt_df['Lama Kosong (jam)'].round(2),
        textposition='auto'
    ))
    fig5b.update_layout(
        barmode='group',
        title="Waktu Pengisian & Pengosongan per Pilihan Dimensi",
        xaxis_title="Tinggi Tangki",
        yaxis_title="Waktu (jam)",
        height=380,
        legend=dict(orientation='h', y=1.08)
    )
    st.plotly_chart(fig5b, use_container_width=True)

    # Rekomendasi
    valid = opt_df[opt_df["Memenuhi Kebutuhan"] == "✅"]
    if not valid.empty:
        best = valid.loc[valid["Lama Isi (jam)"].idxmin()]
        st.markdown(f"""
        <div class="info-box">
        🏆 <b>Rekomendasi Tangki Optimal:</b><br>
        Tinggi <b>{best['Tinggi (m)']} m</b> × Diameter <b>{best['Diameter (m)']} m</b>
        → Volume <b>{best['Volume (m³)']} m³</b><br>
        Lama Isi: <b>{best['Lama Isi (jam)']} jam</b> |
        Lama Kosong: <b>{best['Lama Kosong (jam)']} jam</b> |
        Kapasitas: <b>{best['Kapasitas/orang (L)']} L/orang</b>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="warn-box">
        ⚠️ Tidak ada dimensi yang memenuhi kebutuhan dengan parameter saat ini.
        Coba kurangi kebutuhan atau naikkan safety factor.
        </div>""", unsafe_allow_html=True)

    # ── RINGKASAN ────────────────────────────────────────────────
    st.markdown('<h2 class="sub-header">📝 Ringkasan Hasil Simulasi</h2>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-box">
    <b>Tangki:</b> Ø {cfg.diameter} m × H {cfg.height} m → Volume {cfg.volume_total:.2f} m³<br><br>
    <b>UC-1 · Waktu Pengisian:</b> {te_f:.2f if te_f else "> " + str(t_max)} menit<br>
    <b>UC-2 · Waktu Pengosongan:</b> {te_d:.2f if te_d else "> " + str(t_max)} menit<br>
    <b>UC-3 · Profil Ketinggian:</b> pengisian linier (inlet konstan),
    pengosongan non-linier (Torricelli)<br>
    <b>UC-4 · Bersamaan:</b> Net debit = {net_flow*1000:.3f} L/s →
    {"Tangki terisi" if net_flow > 0 else "Tangki terkuras" if net_flow < 0 else "Steady"}<br>
    <b>UC-5 · Ukuran Optimal:</b> direkomendasikan {best['Tinggi (m)'] if not valid.empty else "–"} m
    × Ø {best['Diameter (m)'] if not valid.empty else "–"} m
    = {best['Volume (m³)'] if not valid.empty else "–"} m³
    </div>""", unsafe_allow_html=True)

else:
    # Belum run
    st.markdown("""
    <div style="text-align:center;padding:3rem;background:#F8FAFC;border-radius:12px;">
        <h3>🚰 Siap memulai simulasi?</h3>
        <p>Atur parameter tangki di <b>sidebar kiri</b>, lalu klik <b>"🚀 Jalankan Semua Simulasi"</b>.</p>
        <p>Semua 5 use case akan otomatis ditampilkan di sini.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<h2 class="sub-header">📋 Use Case yang Akan Disimulasikan</h2>', unsafe_allow_html=True)
    for uc, desc in [
        ("UC-1", "Berapa lama waktu yang dibutuhkan untuk mengisi tangki hingga penuh?"),
        ("UC-2", "Berapa lama waktu yang dibutuhkan untuk mengosongkan tangki?"),
        ("UC-3", "Bagaimana profil ketinggian air dalam tangki berubah terhadap waktu?"),
        ("UC-4", "Bagaimana jika pengisian dan pengosongan terjadi bersamaan?"),
        ("UC-5", "Bagaimana menentukan ukuran tangki yang optimal berdasarkan kebutuhan air?"),
    ]:
        st.markdown(f"""
        <div style="background:#F0F9FF;padding:.6rem 1rem;border-radius:6px;
                    border-left:4px solid #3B82F6;margin:.4rem 0;font-size:.93rem">
        <b>{uc}</b> — {desc}
        </div>""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#9CA3AF;font-size:.82rem">
Simulasi Tangki Air – Continuous Simulation | Modul Praktikum 4 MODSIM 2026<br>
Model: Persamaan Torricelli + Kontinuitas, solusi ODE dengan RK45 (scipy.solve_ivp)
</div>""", unsafe_allow_html=True)
