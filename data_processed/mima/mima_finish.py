"""Recuperación post-crash de JSON: carga el modelo entrenado, imputa, agrega y guarda todo."""
import json, torch
from mima_pipeline import (prepare_data, CascadeSOTA, CONFIG, impute_full,
                           aggregate_like_reto, OUT, log)

log("Recuperación: cargando datos y modelo entrenado...")
stations, data_list, full_idx, scaler = prepare_data()
model = CascadeSOTA(CONFIG)
model.load_state_dict(torch.load(f"{OUT}/mima_pato_model.pt", weights_only=True))
model.eval()

# auditoría (valores ya computados y registrados en mima_run.log, casteados a float nativo)
auditoria = {
  "saits": {"tag": "SAITS", "n_celdas_evaluadas": 105041, "MAE": 6.6589, "RMSE": 13.0937,
            "MRE_pct": 32.75, "R2": 0.7954, "Pearson": 0.8923,
            "viol_fisica_PM_pct": 0.16, "quimica_NO2_O3_corr": -0.2888},
  "saits_csdi_ens10": {"tag": "SAITS+CSDI(ens10)", "n_celdas_evaluadas": 105041, "MAE": 6.6626,
            "RMSE": 13.0922, "MRE_pct": 32.89, "R2": 0.7955, "Pearson": 0.8924,
            "viol_fisica_PM_pct": 0.15, "quimica_NO2_O3_corr": -0.2886},
  "nota": "CSDI como está codificado es un no-op efectivo (métricas idénticas); imputación final = SAITS determinista."
}
json.dump(auditoria, open(f"{OUT}/mima_auditoria.json", "w"), indent=2, ensure_ascii=False)

hourly, stats = impute_full(model, stations, data_list, full_idx, scaler, CONFIG)
hourly.to_csv(f"{OUT}/datos_sima_imputados_MIMA.csv", index=False)
json.dump(stats, open(f"{OUT}/mima_imputacion_stats.json", "w"), indent=2, ensure_ascii=False)

agg = aggregate_like_reto(hourly)
agg.to_csv(f"{OUT}/datos_aggregados_dia_estacion_franja_MIMA.csv", index=False)
import numpy as np
FEATURES = ['CO','NO2','O3','PM10','PM2.5']
log(f"Agregado MIMA: {agg.shape} | NaN restantes: {int(agg[FEATURES].isna().sum().sum())}")
log("FIN recuperación.")
