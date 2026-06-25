# P1 · Retargeting CTR — Simlulación (v3)

## Requisitos

- Python 3.11+
- Sin variables de entorno por ahora (todo corre local con datos sintéticos)

## Estructura del proyecto

```
claro_p1/
├── api/
│   └── main.py            # API FastAPI — sirve el modelo (scoring)
├── app/
│   └── dashboard_p1.py    # Dashboard Streamlit
├── data/
│   ├── generate.py        # Genera datos sintéticos de sesiones
│   └── retargeting_data.csv
├── model/
│   ├── train.py           # Entrena el modelo LightGBM
│   ├── lgbm_retargeting.txt
│   ├── label_encoders.pkl
│   ├── test_scores.csv
│   └── metadata.json
└── requirements.txt
```

## Arquitectura revisada

**Batch cada 30 min** · sin streaming · sin Bigtable · sin RFM

```
GA4 → BigQuery Export (nativo)
  ↓
BigQuery Scheduled Query (cada 30 min)
  → detecta sesiones con begin_checkout/add_to_cart sin purchase en 90 min
  → calcula 14 features de sesión en SQL
  ↓
Vertex AI Endpoint (LightGBM)
  → score 0-1 + bucket + SHAP top-3
  ↓
scores_retargeting (tabla BigQuery)
  ↓
Emblue API → WhatsApp / SMS / Email (frequency capping nativo)
```

## Features del modelo (todos de GA4/VTEX — sin RFM)

- punto_abandono (begin_checkout / add_to_cart / view_item)
- producto_visto, cat_producto
- uso_comparador (comparador de planes)
- tiempo_pagina_s, paginas_sesion
- sesiones_48h (recurrencia reciente)
- items_carrito, device, source_medium
- hora, dia_semana, is_prime_time, is_weekend
- engagement_score (feature compuesto)

## Features eliminados vs v2

- visitas_7d, visitas_30d (RFM — no aplica en telco)
- ctr_historico (requería Bigtable)
- antigüedad_meses, nps_historico (datos CRM, no GA4)

## Costo GCP (producción estable)

~$143–$363 / mes (vs $645–$1,615 de la arquitectura de streaming original)

## Ejecución local

```bash
pip install -r requirements.txt
python data/generate.py        # datos sintéticos
python model/train.py          # entrenar modelo
uvicorn api.main:app --port 8001
streamlit run app/dashboard_p1.py
```

## Vistas del dashboard

1. Overview del pipeline (KPIs + distribución de buckets + arquitectura visual)
2. Scoring de sesión en vivo (payload JSON real hacia Vertex AI)
3. Análisis de features GA4 (punto abandono, hora, producto, comparador)
4. Explicabilidad SHAP
5. Simulador de ahorro WhatsApp (ROI del modelo)
