"""
P1 · Retargeting CTR — Datos sintéticos v3
Arquitectura real: features de sesión GA4/VTEX únicamente.
Sin RFM, sin Bigtable, sin historial de usuario multi-visita.
Etiqueta: CTR en campaña Emblue dentro de 48h post-abandono.
"""
import numpy as np, pandas as pd, random
from pathlib import Path
from datetime import datetime, timedelta
np.random.seed(42); random.seed(42)
N = 12_000

# ── Catálogo real de tienda.claro.com.pe ──────────────────────────────────────
PLANES    = ['Plan Claro 10GB','Plan Claro 20GB','Plan Claro 50GB','Plan Claro 100GB','Plan Hogar 200MB']
CATEGORIAS= ['plan_movil','plan_movil','plan_movil','plan_movil','internet_hogar']
EQUIPOS   = ['Samsung Galaxy A55','iPhone 15','Motorola Edge 50','Xiaomi 14T','Claro Tablet']
PRODUCTOS = PLANES + EQUIPOS
CAT_PROD  = CATEGORIAS + ['equipo','equipo','equipo','equipo','equipo']
DEVICES   = ['mobile','desktop','tablet']
SOURCES   = ['google_cpc','google_organic','facebook_ads','directo','email_claro','whatsapp_link']
PUNTOS_F  = ['view_item','add_to_cart','begin_checkout']

# ── Variables de sesión ───────────────────────────────────────────────────────
N_prod = len(PRODUCTOS)
idx_prod        = np.random.choice(N_prod, N, p=[.18,.15,.22,.12,.08,.10,.07,.04,.02,.02])
producto_visto  = [PRODUCTOS[i] for i in idx_prod]
cat_producto    = [CAT_PROD[i]  for i in idx_prod]

_ph = np.array([.01,.01,.01,.01,.01,.01,.02,.03,.04,.05,.05,.05,
                .06,.06,.05,.05,.06,.07,.08,.09,.08,.06,.04,.01])
_ph = _ph/_ph.sum()
hora            = np.random.choice(range(24), N, p=_ph)
dia_semana      = np.random.choice(range(7), N)
device          = np.random.choice(DEVICES, N, p=[.65,.28,.07])
source_medium   = np.random.choice(SOURCES, N, p=[.28,.22,.18,.15,.10,.07])

# punto de abandono — begin_checkout pesa más en propensión
_pp = np.array([.45,.32,.23])
punto_abandono  = np.random.choice(PUNTOS_F, N, p=_pp)

tiempo_pagina_s = np.clip(np.random.exponential(45, N), 5, 600).astype(int)
paginas_sesion  = np.clip(np.random.negative_binomial(3,.5,N)+2, 1, 20)
uso_comparador  = np.random.binomial(1, .18, N)   # usó el comparador de planes
items_carrito   = np.where(punto_abandono!='view_item',
                           np.clip(np.random.poisson(1.4,N),1,4), 0)
sesiones_48h    = np.clip(np.random.poisson(1.2, N), 0, 6)  # recurrencia reciente

# ── Etiqueta: CTR en Emblue en 48h post-abandono ─────────────────────────────
logit = (
    -2.0
    + 1.4  * (punto_abandono=='begin_checkout').astype(float)
    + 0.7  * (punto_abandono=='add_to_cart').astype(float)
    + 0.6  * (uso_comparador==1).astype(float)
    + 0.5  * (sesiones_48h >= 2).astype(float)
    + 0.8  * (sesiones_48h >= 4).astype(float)
    + 0.4  * (tiempo_pagina_s > 60).astype(float)
    + 0.6  * (tiempo_pagina_s > 180).astype(float)
    + 0.5  * (device=='mobile').astype(float)
    - 0.3  * (device=='tablet').astype(float)
    + 0.7  * np.isin(hora,[18,19,20,21]).astype(float)
    + 0.3  * np.isin(hora,[12,13,14]).astype(float)
    - 0.5  * np.isin(hora,[0,1,2,3,4,5]).astype(float)
    + 0.4  * np.isin(cat_producto,['plan_movil']).astype(float)
    + 0.3  * np.isin(source_medium,['google_cpc','facebook_ads']).astype(float)
    - 0.3  * np.isin(source_medium,['directo']).astype(float)
    + 0.3  * (items_carrito >= 2).astype(float)
    + 0.2  * (paginas_sesion > 5).astype(float)
    + np.random.normal(0, .4, N)
)
prob_ctr = 1/(1+np.exp(-logit))
ctr      = np.random.binomial(1, prob_ctr, N)

fecha_base = datetime(2025,1,1)
fechas     = [fecha_base + timedelta(days=random.randint(0,364)) for _ in range(N)]

df = pd.DataFrame({
    'session_id':       [f"sess_{i:06d}" for i in range(N)],
    'client_id':        [f"GA4_{random.randint(1000000,9999999)}" for _ in range(N)],
    'fecha_sesion':     fechas,
    'hora':             hora,
    'dia_semana':       dia_semana,
    'device':           device,
    'source_medium':    source_medium,
    'producto_visto':   producto_visto,
    'cat_producto':     cat_producto,
    'punto_abandono':   punto_abandono,
    'tiempo_pagina_s':  tiempo_pagina_s,
    'paginas_sesion':   paginas_sesion,
    'uso_comparador':   uso_comparador,
    'items_carrito':    items_carrito,
    'sesiones_48h':     sesiones_48h,
    'ctr':              ctr,
    'prob_ctr_true':    prob_ctr.round(4),
})
output_path = Path(__file__).parent / 'retargeting_data.csv'
df.to_csv(output_path, index=False)
print(f"Dataset P1 v3: {len(df):,} sesiones | CTR rate: {ctr.mean():.2%}")
print(f"Punto abandono: begin_checkout {(punto_abandono=='begin_checkout').mean():.1%} | add_to_cart {(punto_abandono=='add_to_cart').mean():.1%} | view_item {(punto_abandono=='view_item').mean():.1%}")
