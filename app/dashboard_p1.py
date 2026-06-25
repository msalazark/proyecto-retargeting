"""
P1 · Retargeting CTR — Dashboard v3
Arquitectura real: features GA4/VTEX · batch 30 min · Vertex AI · Emblue
streamlit run app/dashboard_p1.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json, pickle, sys, warnings
from pathlib import Path
import lightgbm as lgb
import shap
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

st.set_page_config(
    page_title="P1 · Retargeting CTR | Claro",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BUCKET_COLORS = {
    "Alta":         "#0C447C",
    "Media":        "#378ADD",
    "Baja":         "#B5D4F4",
    "Sin contacto": "#D3D1C7",
}
CANAL_MAP = {"Alta":"WhatsApp","Media":"SMS / Push","Baja":"Email","Sin contacto":"—"}
BUCKET_CANAL_COLOR = {"WhatsApp":"#25D366","SMS / Push":"#EF9F27","Email":"#5F5E5A","—":"#D3D1C7"}

@st.cache_resource
def load_model():
    m  = lgb.Booster(model_file=str(BASE_DIR/'model'/'lgbm_retargeting.txt'))
    md = json.load(open(BASE_DIR/'model'/'metadata.json'))
    le = pickle.load(open(BASE_DIR/'model'/'label_encoders.pkl','rb'))
    return m, md, le

@st.cache_data
def load_data():
    df = pd.read_csv(BASE_DIR/'data'/'retargeting_data.csv')
    sc = pd.read_csv(BASE_DIR/'model'/'test_scores.csv')
    df = df.merge(sc[['session_id','score','bucket','canal']], on='session_id', how='left')
    df['is_prime_time']     = df['hora'].isin([18,19,20,21]).astype(int)
    df['is_begin_checkout'] = (df['punto_abandono']=='begin_checkout').astype(int)
    df['engagement_score']  = (
        df['is_begin_checkout']*4
        + (df['punto_abandono']=='add_to_cart').astype(int)*2
        + df['uso_comparador']*3
        + np.log1p(df['tiempo_pagina_s'])*0.5
        + df['sesiones_48h']*0.8
        + df['paginas_sesion']*0.3
    ).round(3)
    df['fecha_sesion'] = pd.to_datetime(df['fecha_sesion'])
    df['hora_label']   = df['hora'].apply(lambda h: f"{h:02d}:00")
    return df

model, metadata, le_dict = load_model()
FEATURES_ALL = metadata['features']
BUCKETS      = metadata['score_buckets']
df = load_data()
df_scored = df.dropna(subset=['score'])

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/7/7f/Claro_logo.svg/320px-Claro_logo.svg.png", width=110)
    st.markdown("## 📡 P1 · Retargeting CTR")
    st.markdown(f"**Modelo:** `{metadata['model_name']}`")
    st.markdown(f"**Versión:** `{metadata['version']}`")
    st.markdown(f"**AUC-ROC:** `{metadata['metrics']['auc_roc']}`")
    st.markdown(f"**Lift@top20%:** `{metadata['metrics']['lift_top20']}x`")
    st.markdown(f"**Pipeline:** batch cada 30 min")
    st.divider()
    vista = st.radio("Vista", [
        "📊 Overview del pipeline",
        "🎯 Scoring de sesión en vivo",
        "📈 Análisis de features GA4",
        "🔬 Explicabilidad SHAP",
        "💰 Simulador de ahorro WhatsApp",
    ])
    st.divider()
    bucket_filter = st.multiselect("Filtrar buckets", list(BUCKET_COLORS.keys()), default=list(BUCKET_COLORS.keys()))
    punto_filter  = st.multiselect("Punto de abandono", ['begin_checkout','add_to_cart','view_item'], default=['begin_checkout','add_to_cart','view_item'])

df_f = df_scored[df_scored['bucket'].isin(bucket_filter) & df_scored['punto_abandono'].isin(punto_filter)]

# ── VISTA 1: OVERVIEW ─────────────────────────────────────────────────────────
if vista == "📊 Overview del pipeline":
    st.markdown("# 📡 Retargeting CTR · Tienda Virtual Claro")
    st.caption(f"Modelo v3 · Features GA4/VTEX · Batch cada 30 min → Vertex AI → Emblue · {len(df_scored):,} sesiones en test set")

    c1,c2,c3,c4,c5 = st.columns(5)
    total  = len(df_scored)
    alta   = (df_scored['bucket']=='Alta').sum()
    sin_c  = (df_scored['bucket']=='Sin contacto').sum()
    ctr_a  = df_scored[df_scored['bucket']=='Alta']['ctr'].mean()
    ctr_b  = df_scored['ctr'].mean()
    ahorro_pct = sin_c/total

    c1.metric("Sesiones test", f"{total:,}")
    c2.metric("Bucket Alta → WhatsApp", f"{alta:,}", f"{alta/total*100:.1f}%")
    c3.metric("CTR real bucket Alta", f"{ctr_a:.1%}", f"+{ctr_a-ctr_b:.1%} vs media")
    c4.metric("Suppression (< 0.22)", f"{sin_c:,}", f"{ahorro_pct:.1%} no contactados")
    c5.metric("AUC-ROC", f"{metadata['metrics']['auc_roc']:.4f}")

    st.divider()

    st.markdown("#### Arquitectura del pipeline (batch cada 30 min)")
    arq_cols = st.columns(5)
    steps = [
        ("GA4 + BQ Export", "view_item · add_to_cart · begin_checkout", "#E1F5EE", "#085041"),
        ("Scheduled Query", "detecta abandonos 90 min", "#E6F1FB", "#0C447C"),
        ("Vertex AI Endpoint", "LightGBM · score + SHAP", "#EEEDFE", "#3C3489"),
        ("scores_retargeting", "tabla BQ · 30 min lag", "#E6F1FB", "#0C447C"),
        ("Emblue", "segmenta · activa canal", "#FAEEDA", "#633806"),
    ]
    for col, (title, sub, bg, fg) in zip(arq_cols, steps):
        col.markdown(f"""<div style="background:{bg};border-radius:8px;padding:10px;text-align:center">
            <div style="font-size:12px;font-weight:500;color:{fg}">{title}</div>
            <div style="font-size:11px;color:{fg};opacity:.8;margin-top:3px">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Distribución de buckets")
        bdf = df_scored.groupby('bucket').agg(n=('score','count'),ctr_real=('ctr','mean')).reset_index()
        bdf['pct'] = bdf['n']/bdf['n'].sum()*100
        bdf['canal'] = bdf['bucket'].map(CANAL_MAP)
        fig = px.bar(bdf, x='bucket', y='pct', color='bucket',
                     color_discrete_map=BUCKET_COLORS,
                     text=bdf['pct'].apply(lambda x:f"{x:.1f}%"),
                     labels={'pct':'% sesiones','bucket':'Bucket'})
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### CTR real por bucket vs media")
        fig2 = px.bar(bdf, x='bucket', y='ctr_real', color='bucket',
                      color_discrete_map=BUCKET_COLORS,
                      text=bdf['ctr_real'].apply(lambda x:f"{x:.1%}"),
                      labels={'ctr_real':'CTR real','bucket':'Bucket'})
        fig2.add_hline(y=ctr_b, line_dash='dash', line_color='gray',
                       annotation_text=f"Media: {ctr_b:.1%}")
        fig2.update_traces(textposition='outside')
        fig2.update_layout(showlegend=False, height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### Distribución de score por punto de abandono")
        fig3 = px.box(df_scored, x='punto_abandono', y='score',
                      color='punto_abandono',
                      color_discrete_map={
                          'begin_checkout':'#0C447C',
                          'add_to_cart':'#378ADD',
                          'view_item':'#B5D4F4'
                      },
                      labels={'score':'Score','punto_abandono':'Punto de abandono'})
        fig3.update_layout(showlegend=False, height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("#### Canales activados en Emblue")
        canal_dist = df_scored.groupby('canal').size().reset_index(name='n')
        canal_dist['pct'] = canal_dist['n']/canal_dist['n'].sum()*100
        fig4 = px.pie(canal_dist, values='n', names='canal',
                      color='canal', color_discrete_map=BUCKET_CANAL_COLOR, hole=0.4)
        fig4.update_layout(height=280, margin=dict(t=10,b=10))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("#### Tabla resumen por bucket")
    summ = df_scored.groupby('bucket').agg(
        Sesiones=('score','count'), Score_medio=('score','mean'),
        CTR_real=('ctr','mean'), Begin_checkout=('is_begin_checkout','mean'),
        Uso_comparador=('uso_comparador','mean'),
    ).round(3).reset_index()
    summ['Canal_Emblue'] = summ['bucket'].map(CANAL_MAP)
    st.dataframe(summ, use_container_width=True, hide_index=True)

# ── VISTA 2: SCORING EN VIVO ──────────────────────────────────────────────────
elif vista == "🎯 Scoring de sesión en vivo":
    st.markdown("# 🎯 Scoring de sesión abandonada")
    st.caption("Simula el payload que llega al Vertex AI Endpoint desde la BigQuery Scheduled Query")

    PRODUCTOS_CATALOGO = [
        'Plan Claro 10GB','Plan Claro 20GB','Plan Claro 50GB',
        'Plan Claro 100GB','Plan Hogar 200MB',
        'Samsung Galaxy A55','iPhone 15','Motorola Edge 50',
    ]
    SOURCES = ['google_cpc','google_organic','facebook_ads','directo','email_claro','whatsapp_link']
    CAT_MAP = {p: 'plan_movil' if 'Plan' in p else ('internet_hogar' if 'Hogar' in p else 'equipo') for p in PRODUCTOS_CATALOGO}

    def compute_score(inp):
        row = {
            'hora':inp['hora'],'dia_semana':inp['dia_semana'],
            'tiempo_pagina_s':inp['tiempo_pagina_s'],
            'paginas_sesion':inp['paginas_sesion'],
            'uso_comparador':inp['uso_comparador'],
            'items_carrito':inp['items_carrito'],
            'sesiones_48h':inp['sesiones_48h'],
            'is_prime_time':int(inp['hora'] in [18,19,20,21]),
            'is_weekend':int(inp['dia_semana'] in [5,6]),
            'is_begin_checkout':int(inp['punto_abandono']=='begin_checkout'),
            'is_add_to_cart':int(inp['punto_abandono']=='add_to_cart'),
            'is_mobile':int(inp['device']=='mobile'),
            'is_paid':int(inp['source_medium'] in ['google_cpc','facebook_ads']),
            'tiempo_log':np.log1p(inp['tiempo_pagina_s']),
            'engagement_score':(
                int(inp['punto_abandono']=='begin_checkout')*4
                +int(inp['punto_abandono']=='add_to_cart')*2
                +inp['uso_comparador']*3
                +np.log1p(inp['tiempo_pagina_s'])*0.5
                +inp['sesiones_48h']*0.8
                +inp['paginas_sesion']*0.3
            ),
            'device':inp['device'],'source_medium':inp['source_medium'],
            'producto_visto':inp['producto_visto'],
            'cat_producto':inp['cat_producto'],
            'punto_abandono':inp['punto_abandono'],
        }
        df_r = pd.DataFrame([row])
        for col in ['device','source_medium','producto_visto','cat_producto','punto_abandono']:
            le=le_dict[col]; known=list(le.classes_)
            df_r[col]=df_r[col].apply(lambda x: x if x in known else known[0])
            df_r[col]=le.transform(df_r[col])
        return df_r[FEATURES_ALL]

    with st.form("score_form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown("**Sesión GA4**")
            producto  = st.selectbox("Producto visto", PRODUCTOS_CATALOGO, index=2)
            punto     = st.selectbox("Punto de abandono", ['begin_checkout','add_to_cart','view_item'])
            source    = st.selectbox("Source / medium", SOURCES)
            device    = st.selectbox("Dispositivo", ['mobile','desktop','tablet'])
        with c2:
            st.markdown("**Comportamiento**")
            hora      = st.slider("Hora del abandono", 0, 23, 19)
            dia       = st.selectbox("Día semana", list(range(7)), format_func=lambda x:['Lun','Mar','Mié','Jue','Vie','Sáb','Dom'][x])
            tiempo_s  = st.slider("Tiempo en página (seg)", 5, 600, 220)
            paginas   = st.slider("Páginas visitadas", 1, 20, 6)
        with c3:
            st.markdown("**Señales adicionales**")
            comparador= st.checkbox("Usó comparador de planes", value=True)
            items     = st.slider("Items en carrito", 0, 4, 1)
            sesiones  = st.slider("Sesiones en últimas 48h", 0, 6, 2)

        submitted = st.form_submit_button("Calcular score → Vertex AI Endpoint", use_container_width=True)

    if submitted:
        inp = dict(
            hora=hora, dia_semana=dia, device=device, source_medium=source,
            producto_visto=producto, cat_producto=CAT_MAP.get(producto,'plan_movil'),
            punto_abandono=punto, tiempo_pagina_s=tiempo_s,
            paginas_sesion=paginas, uso_comparador=int(comparador),
            items_carrito=items, sesiones_48h=sesiones,
        )
        df_feat = compute_score(inp)
        score   = float(model.predict(df_feat)[0])
        b = BUCKETS
        bucket_r = ("Alta" if score>=b['alta'] else "Media" if score>=b['media'] else "Baja" if score>=b['baja'] else "Sin contacto")
        canal_r  = CANAL_MAP[bucket_r]

        st.divider()
        cg, cd, cs = st.columns([1,1,1])

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=round(score*100,1),
            title={'text':f"Score CTR · bucket {bucket_r}"},
            gauge={'axis':{'range':[0,100]},
                   'bar':{'color':BUCKET_COLORS.get(bucket_r,'#378ADD')},
                   'steps':[
                       {'range':[0,22],'color':'#F1EFE8'},
                       {'range':[22,42],'color':'#D5E4F5'},
                       {'range':[42,68],'color':'#85B7EB'},
                       {'range':[68,100],'color':'#0C447C'},
                   ]}))
        gauge.update_layout(height=240, margin=dict(t=40,b=0,l=10,r=10))
        cg.plotly_chart(gauge, use_container_width=True)

        with cd:
            st.metric("Score", f"{score:.4f}")
            st.metric("Bucket", bucket_r)
            canal_color = BUCKET_CANAL_COLOR.get(canal_r,'#888')
            st.markdown(f"""<div style="background:var(--background-color);border:1px solid {canal_color};border-radius:8px;padding:10px;margin-top:8px">
            <div style="font-size:11px;color:#888">Canal Emblue</div>
            <div style="font-size:18px;font-weight:500;color:{canal_color}">{canal_r}</div>
            </div>""", unsafe_allow_html=True)

        with cs:
            expl = shap.TreeExplainer(model)
            sv = expl.shap_values(df_feat)
            if isinstance(sv,list): sv=sv[1]
            sv=sv[0]
            top5=sorted(zip(FEATURES_ALL,sv),key=lambda x:abs(x[1]),reverse=True)[:5]
            st.markdown("**Top 5 razones (SHAP)**")
            for feat,val in top5:
                icon = "🟢 ↑" if val>0 else "🔴 ↓"
                st.write(f"{icon} `{feat}` : `{val:+.3f}`")

        st.markdown("**Payload JSON → Vertex AI Endpoint (POST /score)**")
        payload = {k:v for k,v in inp.items()}
        payload['session_id'] = f"sess_{np.random.randint(100000,999999)}"
        payload['client_id']  = f"GA4_{np.random.randint(1000000,9999999)}"
        st.code(json.dumps(payload, indent=2, ensure_ascii=False), language='json')

# ── VISTA 3: ANÁLISIS DE FEATURES GA4 ────────────────────────────────────────
elif vista == "📈 Análisis de features GA4":
    st.markdown("# 📈 Features reales de GA4/VTEX")
    st.caption("Todos los features son calculables con SQL sobre el BigQuery Export de GA4 — sin infraestructura adicional")

    col1,col2 = st.columns(2)
    with col1:
        st.markdown("#### Score por punto de abandono del funnel")
        pa_stats = df_f.groupby('punto_abandono').agg(
            score_medio=('score','mean'), ctr_real=('ctr','mean'), n=('score','count')
        ).reset_index()
        fig = px.bar(pa_stats, x='punto_abandono', y='score_medio',
                     color='punto_abandono',
                     color_discrete_map={'begin_checkout':'#0C447C','add_to_cart':'#378ADD','view_item':'#B5D4F4'},
                     text=pa_stats['score_medio'].apply(lambda x:f"{x:.3f}"),
                     labels={'score_medio':'Score promedio','punto_abandono':'Punto de abandono'})
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, height=300, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Score promedio por hora del día")
        hourly = df_f.groupby('hora')['score'].mean().reset_index()
        fig2 = px.line(hourly, x='hora', y='score', markers=True,
                       labels={'hora':'Hora del abandono','score':'Score promedio'})
        fig2.add_vrect(x0=17.5, x1=21.5, fillcolor="#FAEEDA", opacity=0.4, annotation_text="Prime time")
        fig2.update_layout(height=300, margin=dict(t=10,b=10))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### CTR real por producto visto")
        prod_ctr = df_f.groupby('producto_visto').agg(
            ctr=('ctr','mean'), n=('ctr','count')
        ).reset_index().sort_values('ctr', ascending=True)
        fig3 = px.bar(prod_ctr, x='ctr', y='producto_visto', orientation='h',
                      color='ctr', color_continuous_scale='Blues',
                      labels={'ctr':'CTR real','producto_visto':'Producto'})
        fig3.update_layout(showlegend=False, height=300, margin=dict(t=10,b=10))
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("#### Score vs tiempo en página del plan")
        sample = df_f.sample(min(600,len(df_f)), random_state=42)
        fig4 = px.scatter(sample, x='tiempo_pagina_s', y='score',
                          color='bucket', color_discrete_map=BUCKET_COLORS,
                          opacity=0.6,
                          labels={'tiempo_pagina_s':'Tiempo en página (seg)','score':'Score CTR'})
        fig4.update_layout(height=300, margin=dict(t=10,b=10))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("#### Uso del comparador de planes vs score")
    comp_stats = df_f.groupby(['uso_comparador','bucket']).size().reset_index(name='n')
    comp_stats['uso_comparador'] = comp_stats['uso_comparador'].map({0:'No usó comparador',1:'Usó comparador'})
    fig5 = px.bar(comp_stats, x='uso_comparador', y='n', color='bucket',
                  color_discrete_map=BUCKET_COLORS, barmode='stack',
                  labels={'n':'Sesiones','uso_comparador':'Comparador de planes'})
    fig5.update_layout(height=260, margin=dict(t=10,b=10))
    st.plotly_chart(fig5, use_container_width=True)

# ── VISTA 4: SHAP ─────────────────────────────────────────────────────────────
elif vista == "🔬 Explicabilidad SHAP":
    st.markdown("# 🔬 Explicabilidad SHAP del modelo")
    st.caption("Features ordenados por importancia global — todos derivados de GA4/VTEX")

    shap_data = pd.DataFrame(metadata['shap_top10'])
    shap_data['shap_mean'] = shap_data['shap_mean'].astype(float)

    col1,col2 = st.columns(2)
    with col1:
        st.markdown("#### Importancia global (SHAP mean |value|)")
        fig = px.bar(shap_data.sort_values('shap_mean'), x='shap_mean', y='feature',
                     orientation='h', color='shap_mean', color_continuous_scale='Blues',
                     labels={'shap_mean':'SHAP mean |value|','feature':'Feature'})
        fig.update_layout(height=400, margin=dict(t=10,b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Interpretación de negocio")
        interp = {
            'engagement_score':   '📊 Score compuesto: begin_checkout + uso comparador + tiempo en página + sesiones_48h. La señal más potente del modelo.',
            'items_carrito':      '🛒 Más de 1 item en el carrito (plan + equipo) indica mayor compromiso y ticket más alto.',
            'is_mobile':          '📱 Usuarios en mobile tienen mayor CTR en prime time — coherente con comportamiento telco.',
            'is_prime_time':      '⏰ Abandonos entre 18–21h tienen mayor propensión a responder una comunicación en las siguientes 2h.',
            'hora':               '🕐 La hora exacta del abandono refina el efecto de prime time con mayor granularidad.',
            'producto_visto':     '📦 Ver Plan 50GB o 100GB indica upgrade intent — mayor propensión que ver equipos.',
            'punto_abandono':     '🔁 begin_checkout > add_to_cart > view_item como señal de urgencia en el funnel.',
            'source_medium':      '🔗 Paid (CPC + Social Ads) tiene mayor CTR histórico que orgánico o directo.',
            'cat_producto':       '📋 plan_movil > internet_hogar > equipo en propensión de CTR post-abandono.',
            'sesiones_48h':       '🔄 2+ sesiones en 48h = decisión activa en curso. Señal de recurrencia reciente.',
        }
        for _, row in shap_data.head(5).iterrows():
            feat = row['feature']
            st.info(f"**{feat}** · SHAP: `{row['shap_mean']:.4f}`\n\n{interp.get(feat,'Feature relevante del modelo.')}")

    st.markdown("#### Métricas del modelo")
    m = metadata['metrics']
    mc1,mc2,mc3,mc4,mc5 = st.columns(5)
    mc1.metric("AUC-ROC", f"{m['auc_roc']:.4f}")
    mc2.metric("Avg Precision", f"{m['average_prec']:.4f}")
    mc3.metric("KS Statistic", f"{m['ks_statistic']:.4f}")
    mc4.metric("Precision@top20%", f"{m['precision_top20']:.4f}")
    mc5.metric("Lift@top20%", f"{m['lift_top20']:.2f}x")

    st.info("**Nota sobre el AUC:** Con datos sintéticos el AUC es 0.71. En producción con datos reales de GA4 + etiquetas de CTR de Emblue, el target es ≥ 0.78, consistente con el nivel de señal esperado de features de comportamiento en sesión de telco.")

# ── VISTA 5: SIMULADOR DE AHORRO ──────────────────────────────────────────────
elif vista == "💰 Simulador de ahorro WhatsApp":
    st.markdown("# 💰 Simulador de ahorro en costo de comunicaciones")
    st.caption("Calcula el ROI de suprimir el bucket Sin contacto y priorizar WhatsApp al bucket Alta")

    col_s, col_r = st.columns([1,2])
    with col_s:
        st.markdown("**Parámetros de costo**")
        costo_wsp   = st.number_input("Costo WhatsApp por envío (USD)", value=0.05, step=0.01, format="%.3f")
        costo_sms   = st.number_input("Costo SMS/Push por envío (USD)", value=0.015, step=0.005, format="%.3f")
        costo_email = st.number_input("Costo Email por envío (USD)",    value=0.003, step=0.001, format="%.4f")
        vol_diario  = st.number_input("Abandonos diarios estimados",    value=2000, step=100)
        st.markdown("**Escenario actual (sin modelo)**")
        pct_wsp_actual = st.slider("% que recibe WhatsApp (sin scoring)", 0, 100, 40)

    bdf = df_scored.groupby('bucket').agg(n=('score','count')).reset_index()
    total_test = bdf['n'].sum()
    pcts = {row['bucket']: row['n']/total_test for _,row in bdf.iterrows()}

    with col_r:
        st.markdown("#### Comparativa de costo diario")

        # Sin modelo: todos reciben según reparto actual
        costo_actual = vol_diario * (
            pct_wsp_actual/100 * costo_wsp
            + (1-pct_wsp_actual/100) * costo_sms
        )

        # Con modelo: distribución real del test set
        costo_modelo = vol_diario * (
            pcts.get('Alta',0)         * costo_wsp
            + pcts.get('Media',0)      * costo_sms
            + pcts.get('Baja',0)       * costo_email
            + pcts.get('Sin contacto',0) * 0  # suppression
        )

        ahorro_dia   = costo_actual - costo_modelo
        ahorro_mes   = ahorro_dia * 30
        ahorro_anual = ahorro_dia * 365

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Costo diario sin modelo",  f"${costo_actual:.0f}")
        m2.metric("Costo diario con modelo",  f"${costo_modelo:.0f}", f"-${ahorro_dia:.0f}")
        m3.metric("Ahorro mensual",           f"${ahorro_mes:.0f}")
        m4.metric("Ahorro anual estimado",    f"${ahorro_anual:.0f}")

        comparativa = pd.DataFrame({
            'Escenario': ['Sin modelo (actual)','Con modelo (scored)'],
            'WhatsApp':  [vol_diario*pct_wsp_actual/100,  vol_diario*pcts.get('Alta',0)],
            'SMS/Push':  [vol_diario*(1-pct_wsp_actual/100)*0.6, vol_diario*pcts.get('Media',0)],
            'Email':     [vol_diario*(1-pct_wsp_actual/100)*0.4, vol_diario*pcts.get('Baja',0)],
            'Suppressed':[0, vol_diario*pcts.get('Sin contacto',0)],
        })
        fig = px.bar(comparativa.melt(id_vars='Escenario',var_name='Canal',value_name='Envíos'),
                     x='Escenario', y='Envíos', color='Canal',
                     color_discrete_map={'WhatsApp':'#25D366','SMS/Push':'#EF9F27','Email':'#888780','Suppressed':'#D3D1C7'},
                     barmode='stack', labels={'Envíos':'Envíos diarios'})
        fig.update_layout(height=320, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.info(f"La suppression del bucket Sin contacto ({pcts.get('Sin contacto',0):.1%} de los abandonos) y la concentración de WhatsApp en el bucket Alta ({pcts.get('Alta',0):.1%}) son los principales drivers del ahorro. El ahorro anual estimado de **${ahorro_anual:,.0f} USD** no incluye el uplift de CTR del bucket Alta.")
