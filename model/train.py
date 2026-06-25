"""
P1 · Retargeting CTR — Training LightGBM v3
Features reales GA4/VTEX. Sin RFM, sin Bigtable.
Etiqueta: CTR en campaña Emblue 48h post-abandono.
"""
import sys, pandas as pd, numpy as np, lightgbm as lgb, shap, json, pickle, warnings, os
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import ks_2samp
warnings.filterwarnings('ignore'); np.random.seed(42)

BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'retargeting_data.csv'
MODEL_DIR = BASE_DIR / 'model'

CONFIG = {
    "model_name": "retargeting_ctr_lgbm_v3",
    "target": "ctr",
    "score_buckets": {"alta": 0.68, "media": 0.42, "baja": 0.22},
    "lgbm_params": {
        "objective":"binary","metric":"auc","boosting_type":"gbdt",
        "num_leaves":63,"learning_rate":0.04,"n_estimators":900,
        "feature_fraction":0.8,"bagging_fraction":0.8,"bagging_freq":5,
        "min_child_samples":20,"reg_alpha":0.1,"reg_lambda":0.1,
        "random_state":42,"verbose":-1,"n_jobs":-1,
    }
}

FEATURES_NUM = [
    'hora','dia_semana','tiempo_pagina_s','paginas_sesion',
    'uso_comparador','items_carrito','sesiones_48h',
    'is_prime_time','is_weekend','is_begin_checkout','is_add_to_cart',
    'is_mobile','is_paid','tiempo_log','engagement_score',
]
FEATURES_CAT = ['device','source_medium','producto_visto','cat_producto','punto_abandono']
FEATURES_ALL = FEATURES_NUM + FEATURES_CAT

print("="*60); print("P1 · RETARGETING CTR — TRAINING v3 (features GA4/VTEX)"); print("="*60)
df = pd.read_csv(DATA_PATH)
print(f"\n[DATA] {len(df):,} sesiones | CTR: {df['ctr'].mean():.2%}")

# Feature engineering — todo derivable de GA4 en BigQuery SQL
df['is_prime_time']     = df['hora'].isin([18,19,20,21]).astype(int)
df['is_weekend']        = df['dia_semana'].isin([5,6]).astype(int)
df['is_begin_checkout'] = (df['punto_abandono']=='begin_checkout').astype(int)
df['is_add_to_cart']    = (df['punto_abandono']=='add_to_cart').astype(int)
df['is_mobile']         = (df['device']=='mobile').astype(int)
df['is_paid']           = df['source_medium'].isin(['google_cpc','facebook_ads']).astype(int)
df['tiempo_log']        = np.log1p(df['tiempo_pagina_s'])
df['engagement_score']  = (
    df['is_begin_checkout'] * 4
    + df['is_add_to_cart']  * 2
    + df['uso_comparador']  * 3
    + df['tiempo_log']      * 0.5
    + df['sesiones_48h']    * 0.8
    + df['paginas_sesion']  * 0.3
).round(4)

le_dict = {}
for col in FEATURES_CAT:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

df = df.sort_values('fecha_sesion').reset_index(drop=True)
n=len(df); n_test=int(n*.15); n_val=int(n*.15)
df_train=df.iloc[:n-n_test-n_val]; df_val=df.iloc[n-n_test-n_val:n-n_test]; df_test=df.iloc[n-n_test:]
X_train,y_train=df_train[FEATURES_ALL],df_train['ctr']
X_val,  y_val  =df_val[FEATURES_ALL],  df_val['ctr']
X_test, y_test =df_test[FEATURES_ALL], df_test['ctr']
print(f"\n[SPLIT] Train:{len(X_train):,} | Val:{len(X_val):,} | Test:{len(X_test):,}")

model = lgb.LGBMClassifier(**CONFIG["lgbm_params"])
model.fit(X_train,y_train,eval_set=[(X_val,y_val)],
          callbacks=[lgb.early_stopping(60,verbose=False),lgb.log_evaluation(200)])

prob = model.predict_proba(X_test)[:,1]
auc  = roc_auc_score(y_test,prob)
ap   = average_precision_score(y_test,prob)
ks,_ = ks_2samp(prob[y_test==1],prob[y_test==0])
n_top= int(len(y_test)*.20)
pat20= y_test.iloc[np.argsort(prob)[::-1][:n_top]].mean()
lift = pat20/y_test.mean()

print(f"\n{'─'*50}")
print(f"  AUC-ROC:           {auc:.4f}  {'✓' if auc>=0.78 else '~'}")
print(f"  Average Precision: {ap:.4f}")
print(f"  KS Statistic:      {ks:.4f}")
print(f"  Precision@top20%:  {pat20:.4f}")
print(f"  Lift@top20%:       {lift:.2f}x")
print(f"{'─'*50}")

b=CONFIG["score_buckets"]
def bucket(s):
    if s>=b['alta']:  return "Alta"
    if s>=b['media']: return "Media"
    if s>=b['baja']:  return "Baja"
    return "Sin contacto"

df_test=df_test.copy(); df_test['score']=prob; df_test['bucket']=df_test['score'].apply(bucket)

# canal por bucket
canal_map = {"Alta":"WhatsApp","Media":"SMS / Push","Baja":"Email","Sin contacto":"—"}
df_test['canal'] = df_test['bucket'].map(canal_map)

bstats=df_test.groupby('bucket').agg(n=('ctr','count'),ctr_real=('ctr','mean'),score_medio=('score','mean')).round(3)
bstats['pct']=(bstats['n']/len(df_test)*100).round(1)
bstats['canal']=bstats.index.map(canal_map)
print("\n[BUCKETS]"); print(bstats.to_string())

print("\n[SHAP] Calculando...")
explainer=shap.TreeExplainer(model)
shap_s=X_test.sample(500,random_state=42)
shap_v=explainer.shap_values(shap_s)
if isinstance(shap_v,list): shap_v=shap_v[1]
shap_imp=pd.DataFrame({'feature':FEATURES_ALL,'shap_mean':np.abs(shap_v).mean(axis=0)}).sort_values('shap_mean',ascending=False)
print("\n  Top 10 features (reales GA4/VTEX):")
for _,r in shap_imp.head(10).iterrows():
    print(f"  {r['feature']:25s} {r['shap_mean']:.4f}  {'█'*int(r['shap_mean']*50)}")

os.makedirs(MODEL_DIR,exist_ok=True)
model.booster_.save_model(str(MODEL_DIR / 'lgbm_retargeting.txt'))
metadata={
    "model_name":CONFIG["model_name"],"version":"v3","train_date":str(pd.Timestamp.now().date()),
    "features":FEATURES_ALL,"features_num":FEATURES_NUM,"features_cat":FEATURES_CAT,
    "le_dict":{k:list(v.classes_) for k,v in le_dict.items()},
    "score_buckets":CONFIG["score_buckets"],
    "canal_map":canal_map,
    "metrics":{"auc_roc":round(auc,4),"average_prec":round(ap,4),
               "ks_statistic":round(ks,4),"precision_top20":round(pat20,4),"lift_top20":round(lift,4)},
    "shap_top10":shap_imp.head(10)[['feature','shap_mean']].to_dict('records'),
    "best_iteration":int(model.best_iteration_),
    "arquitectura": "batch_30min · GA4_BQ_export · Vertex_AI_Endpoint · Emblue",
    "features_eliminados": ["visitas_7d","visitas_30d","RFM","ctr_historico","antigüedad_meses","nps_historico"]
}
json.dump(metadata,open(MODEL_DIR / 'metadata.json','w'),indent=2,ensure_ascii=False)
pickle.dump(le_dict,open(MODEL_DIR / 'label_encoders.pkl','wb'))
df_test[['session_id','client_id','score','bucket','canal','ctr']].to_csv(MODEL_DIR / 'test_scores.csv',index=False)
print(f"\n[OK] Modelo v3 guardado | AUC-ROC: {auc:.4f}")
print(f"     Features GA4/VTEX únicamente — sin RFM ni Bigtable")
