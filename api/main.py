"""
P1 · Retargeting CTR — API FastAPI v3
Arquitectura real: batch scoring cada 30 min desde BQ → Vertex AI Endpoint.
Este endpoint simula el Vertex AI Endpoint en local.
Producción: desplegar en Vertex AI Endpoint (no Cloud Run).
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from pathlib import Path
import lightgbm as lgb
import numpy as np, pandas as pd, shap, json, pickle
from datetime import datetime

MODEL_DIR     = Path(__file__).resolve().parent.parent / 'model'
MODEL_PATH    = MODEL_DIR / 'lgbm_retargeting.txt'
METADATA_PATH = MODEL_DIR / 'metadata.json'
LE_PATH       = MODEL_DIR / 'label_encoders.pkl'

model    = lgb.Booster(model_file=MODEL_PATH)
metadata = json.load(open(METADATA_PATH))
le_dict  = pickle.load(open(LE_PATH,'rb'))
FEATURES_ALL = metadata['features']
BUCKETS      = metadata['score_buckets']
CANAL_MAP    = metadata['canal_map']
explainer    = shap.TreeExplainer(model)

app = FastAPI(
    title="P1 · Retargeting CTR — Scoring API (Vertex AI Endpoint local)",
    description="""
    Scoring batch de sesiones de abandono en tienda.claro.com.pe.
    Features: eventos GA4/VTEX únicamente (punto de abandono, producto, tiempo, dispositivo, etc.)
    Sin RFM, sin Bigtable, sin historial de usuario a largo plazo.
    En producción: este endpoint corre en Vertex AI, invocado desde BigQuery Scheduled Query cada 30 min.
    """,
    version="3.0.0",
)

class SesionAbandonada(BaseModel):
    session_id:      str
    client_id:       str                       = Field(..., description="GA4 client_id")
    hora:            int                       = Field(..., ge=0, le=23)
    dia_semana:      int                       = Field(..., ge=0, le=6)
    device:          str                       = Field(..., description="mobile | desktop | tablet")
    source_medium:   str                       = Field(..., description="google_cpc | google_organic | facebook_ads | directo | email_claro | whatsapp_link")
    producto_visto:  str                       = Field(..., description="Nombre del plan o equipo")
    cat_producto:    str                       = Field(..., description="plan_movil | internet_hogar | equipo")
    punto_abandono:  str                       = Field(..., description="view_item | add_to_cart | begin_checkout")
    tiempo_pagina_s: int                       = Field(..., ge=0, description="Segundos en la página del producto")
    paginas_sesion:  int                       = Field(..., ge=1)
    uso_comparador:  int                       = Field(..., ge=0, le=1, description="1 si usó el comparador de planes")
    items_carrito:   int                       = Field(..., ge=0)
    sesiones_48h:    int                       = Field(..., ge=0, description="Sesiones del mismo client_id en las últimas 48h")

class ScoreResult(BaseModel):
    session_id:      str
    client_id:       str
    score:           float
    bucket:          str
    canal_emblue:    str
    shap_top3:       List[dict]
    scored_at:       str
    model_version:   str

class BatchRequest(BaseModel):
    sesiones: List[SesionAbandonada]
    ciclo_id: Optional[str] = None   # identificador del ciclo de 30 min

class BatchResponse(BaseModel):
    ciclo_id:     Optional[str]
    total:        int
    distribution: dict
    results:      List[ScoreResult]
    scored_at:    str

def build_features(s: SesionAbandonada) -> pd.DataFrame:
    d = s.model_dump()
    row = {
        'hora':             d['hora'],
        'dia_semana':       d['dia_semana'],
        'tiempo_pagina_s':  d['tiempo_pagina_s'],
        'paginas_sesion':   d['paginas_sesion'],
        'uso_comparador':   d['uso_comparador'],
        'items_carrito':    d['items_carrito'],
        'sesiones_48h':     d['sesiones_48h'],
        'is_prime_time':    int(d['hora'] in [18,19,20,21]),
        'is_weekend':       int(d['dia_semana'] in [5,6]),
        'is_begin_checkout':int(d['punto_abandono']=='begin_checkout'),
        'is_add_to_cart':   int(d['punto_abandono']=='add_to_cart'),
        'is_mobile':        int(d['device']=='mobile'),
        'is_paid':          int(d['source_medium'] in ['google_cpc','facebook_ads']),
        'tiempo_log':       np.log1p(d['tiempo_pagina_s']),
        'engagement_score': (
            int(d['punto_abandono']=='begin_checkout') * 4
            + int(d['punto_abandono']=='add_to_cart') * 2
            + d['uso_comparador'] * 3
            + np.log1p(d['tiempo_pagina_s']) * 0.5
            + d['sesiones_48h'] * 0.8
            + d['paginas_sesion'] * 0.3
        ),
        'device':           d['device'],
        'source_medium':    d['source_medium'],
        'producto_visto':   d['producto_visto'],
        'cat_producto':     d['cat_producto'],
        'punto_abandono':   d['punto_abandono'],
    }
    df = pd.DataFrame([row])
    for col in ['device','source_medium','producto_visto','cat_producto','punto_abandono']:
        le = le_dict[col]; known = list(le.classes_)
        df[col] = df[col].apply(lambda x: x if x in known else known[0])
        df[col] = le.transform(df[col])
    return df[FEATURES_ALL]

def assign_bucket(score: float) -> str:
    b = BUCKETS
    if score >= b['alta']:  return "Alta"
    if score >= b['media']: return "Media"
    if score >= b['baja']:  return "Baja"
    return "Sin contacto"

def get_shap_top3(df_feat: pd.DataFrame) -> List[dict]:
    sv = explainer.shap_values(df_feat)
    if isinstance(sv, list): sv = sv[1]
    sv = sv[0]
    pairs = sorted(zip(FEATURES_ALL, sv), key=lambda x: abs(x[1]), reverse=True)[:3]
    return [{"feature":f, "shap_value":round(v,4), "direction":"↑" if v>0 else "↓"} for f,v in pairs]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": metadata['model_name'],
        "version": metadata['version'],
        "arquitectura": metadata['arquitectura'],
        "auc_roc": metadata['metrics']['auc_roc'],
        "train_date": metadata['train_date'],
        "features_count": len(FEATURES_ALL),
        "features_eliminados": metadata['features_eliminados'],
    }

@app.post("/score", response_model=ScoreResult)
def score_sesion(sesion: SesionAbandonada):
    try:
        df_feat = build_features(sesion)
        score   = float(model.predict(df_feat)[0])
        bucket  = assign_bucket(score)
        return ScoreResult(
            session_id=sesion.session_id, client_id=sesion.client_id,
            score=round(score,4), bucket=bucket,
            canal_emblue=CANAL_MAP[bucket],
            shap_top3=get_shap_top3(df_feat),
            scored_at=datetime.utcnow().isoformat(),
            model_version=metadata['model_name'],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/score/batch", response_model=BatchResponse)
def score_batch(req: BatchRequest):
    """
    Endpoint principal. En producción es invocado por BigQuery Scheduled Query
    con el batch de sesiones abandonadas de los últimos 90 min.
    """
    results = []
    dist = {"Alta":0,"Media":0,"Baja":0,"Sin contacto":0}
    for s in req.sesiones:
        try:
            df_feat = build_features(s)
            score   = float(model.predict(df_feat)[0])
            bucket  = assign_bucket(score)
            dist[bucket] += 1
            results.append(ScoreResult(
                session_id=s.session_id, client_id=s.client_id,
                score=round(score,4), bucket=bucket,
                canal_emblue=CANAL_MAP[bucket],
                shap_top3=get_shap_top3(df_feat),
                scored_at=datetime.utcnow().isoformat(),
                model_version=metadata['model_name'],
            ))
        except Exception as e:
            pass
    return BatchResponse(
        ciclo_id=req.ciclo_id, total=len(results),
        distribution=dist, results=results,
        scored_at=datetime.utcnow().isoformat(),
    )

@app.get("/model/info")
def model_info():
    return metadata

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
