"""
MIMA-v1 (SAITS + CSDI) aplicado a los datos del reto de Pato.
Port FIEL del código del Equipo 6 (Final_SIMA.ipynb, repo MA2003B-Equipo-6-MIMA-v6),
con las adaptaciones mínimas necesarias, todas documentadas:

  [A1] F = 5 features (CO, NO2, O3, PM10, PM2.5): el dataset del reto no incluye
       meteorología ni NO/NOX/SO2 (MIMA original: F=15).
  [A2] Validación química: correlación NO2 vs O3 (MIMA usaba NOX vs O3; NOX no existe aquí).
  [A3] TRAIN_STRIDE = 24 h entre ventanas de entrenamiento (MIMA original: stride 1, en GPU).
       El filtro de validez (>20% de celdas observadas) es idéntico.
  [A4] Entrenamiento en CPU con semillas fijas (reproducible).
  [A5] Imputación final con SAITS determinista (misma vía que la auditoría del Equipo 6,
       que corre "solo SAITS para estructura"); el refinamiento CSDI se entrena igual y su
       efecto se reporta como métrica, pero no se inyecta ruido al dataset de análisis.
Resto del protocolo idéntico: ventana 168 h, MinMaxScaler global, NaN->0 + máscara,
masking artificial 20%, Adam lr=1e-3, 50 épocas, batch 32, loss = MSE(SAITS) + MSE(ruido CSDI),
auditoría con huecos artificiales (MAE/RMSE/MRE/R² desnormalizados) + física PM2.5<=PM10.
"""
import os, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

torch.manual_seed(2026); np.random.seed(2026)
torch.set_num_threads(max(1, os.cpu_count() or 2))

BASE = "/root/estancia_work"
DATA = f"{BASE}/repos/Multivariate-Analysis-of-Environmental-Data/data_processed"
OUT  = f"{BASE}/analisis/out"; os.makedirs(OUT, exist_ok=True)

CONFIG = {
    'seq_len': 168,
    'features': 5,
    'batch_size': 32,
    'hidden_size': 64,   # d_model del Equipo 6
    'diff_steps': 50,
    'epochs': 50,
    'train_stride': 24,  # [A3]
    'device': torch.device("cpu"),
}
FEATURES = ['CO', 'NO2', 'O3', 'PM10', 'PM2.5']  # [A1]

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ------------------------------------------------------------------ datos
def prepare_data():
    """Equivalente del LowMemDataProcessor del Equipo 6, partiendo del formato largo del reto."""
    log("Cargando datos_sima_limpios_combined.csv ...")
    df = pd.read_csv(f"{DATA}/datos_sima_limpios_combined.csv", parse_dates=["date"])
    # duplicados -> media (mismo criterio que el groupby('time').mean() del Equipo 6)
    stations = sorted(df["estacion"].unique())
    log(f"Estaciones: {stations}")

    # scaler global ajustado sobre los valores crudos (como el Equipo 6: fit antes por columna)
    wide_all = df.pivot_table(index=["date", "estacion"], columns="parametro",
                              values="valor", aggfunc="mean")[FEATURES]
    scaler = MinMaxScaler()
    scaler.fit(wide_all.values)  # ignora NaN en fit (sklearn)

    data_list, index_maps = [], []
    t0 = pd.Timestamp("2023-01-01 00:00:00"); t1 = pd.Timestamp("2025-06-30 23:00:00")
    full_idx = pd.date_range(t0, t1, freq="h")
    for st in stations:
        w = wide_all.xs(st, level="estacion").reindex(full_idx)
        vals = scaler.transform(w.values).astype(np.float32)
        data_list.append(vals)
        index_maps.append(full_idx)
        miss = np.isnan(vals).mean(axis=0)
        log(f"  {st}: {len(vals)} h | faltantes por var: " +
            ", ".join(f"{f}={m:.1%}" for f, m in zip(FEATURES, miss)))
    return stations, data_list, full_idx, scaler

def build_train_indices(data_list, seq_len, stride):
    """Filtro de validez idéntico (>20% de celdas observadas por ventana)."""
    valid = []
    for i, arr in enumerate(data_list):
        obs = ~np.isnan(arr)
        n = len(arr); total_cells = seq_len * arr.shape[1]
        for s in range(0, n - seq_len + 1, stride):
            if obs[s:s+seq_len].sum() / total_cells > 0.2:
                valid.append((i, s))
    return valid

class LazyAirQualityDataset(Dataset):
    """Copia del Equipo 6."""
    def __init__(self, data_list, valid_indices, seq_len):
        self.data_list, self.valid_indices, self.seq_len = data_list, valid_indices, seq_len
    def __len__(self): return len(self.valid_indices)
    def __getitem__(self, idx):
        i, s = self.valid_indices[idx]
        window = self.data_list[i][s:s+self.seq_len]
        return {
            'observed_data': torch.from_numpy(np.nan_to_num(window, nan=0.0)).float(),
            'observed_mask': torch.from_numpy((~np.isnan(window)).astype(np.float32)),
        }

# ------------------------------------------------------------------ arquitectura (copia literal)
class SAITS_Base(nn.Module):
    def __init__(self, num_features, seq_len, d_model=64, n_head=4):
        super().__init__()
        self.input_projection = nn.Linear(num_features * 2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_head, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.output_projection = nn.Linear(d_model, num_features)
    def forward(self, x, mask):
        x_combined = torch.cat([x, mask], dim=-1)
        x_emb = self.input_projection(x_combined)
        encoded = self.transformer(x_emb)
        imputed = self.output_projection(encoded)
        x_filled = x * mask + imputed * (1 - mask)
        return x_filled, imputed

class CSDI_Base(nn.Module):
    def __init__(self, num_features, seq_len, d_model=64):
        super().__init__()
        self.time_embedding = nn.Embedding(seq_len, d_model)
        self.feature_embedding = nn.Embedding(num_features, d_model)
        self.residual_layers = nn.Sequential(
            nn.Linear(num_features + d_model, 128), nn.ReLU(), nn.Linear(128, num_features))
        self.cond_projection = nn.Linear(num_features, d_model)
    def forward(self, x_noisy, t_step, saits_condition):
        cond_emb = self.cond_projection(saits_condition)
        net_input = torch.cat([x_noisy, cond_emb], dim=-1)
        return self.residual_layers(net_input)

class CascadeSOTA(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.saits = SAITS_Base(config['features'], config['seq_len'], d_model=config['hidden_size'])
        self.csdi  = CSDI_Base(config['features'], config['seq_len'], d_model=config['hidden_size'])

# ------------------------------------------------------------------ entrenamiento (protocolo idéntico)
def train_scale_model(dataloader, config):
    model = CascadeSOTA(config).to(config['device'])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    log(f"Entrenando {config['epochs']} épocas | {len(dataloader)} lotes/época ...")
    model.train()
    hist = []
    for epoch in range(config['epochs']):
        total_loss, t_start = 0.0, time.time()
        for batch in dataloader:
            x = batch['observed_data']; mask = batch['observed_mask']
            rand_mask = (torch.rand_like(x) > 0.2).float()
            target_mask = mask * rand_mask
            x_input = x * target_mask
            optimizer.zero_grad()
            noise = torch.randn_like(x)
            t = torch.randint(0, config['diff_steps'], (x.shape[0],))
            x_coarse, _ = model.saits(x_input, target_mask)
            pred_noise = model.csdi(noise, t, x_coarse)
            loss = F.mse_loss(x_coarse*mask, x*mask) + F.mse_loss(pred_noise, noise)
            loss.backward(); optimizer.step()
            total_loss += loss.item()
        avg = total_loss/len(dataloader); hist.append(avg)
        log(f"  Epoch {epoch+1}/{config['epochs']} | Loss {avg:.5f} | {time.time()-t_start:.0f}s")
    return model, hist

# ------------------------------------------------------------------ auditoría (celda 16 del Equipo 6)
def denorm(arr_norm, scaler):
    shp = arr_norm.shape
    return scaler.inverse_transform(arr_norm.reshape(-1, shp[-1])).reshape(shp)

def audit(model, dataloader, scaler, config, mask_ratio=0.2, max_batches=20, use_csdi=False, tag=""):
    model.eval()
    all_real, all_imp = [], []
    phys_flags, chem_pairs = [], []
    g = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches: break
            x = batch['observed_data']; mask_orig = batch['observed_mask']
            rand_mask = (torch.rand(x.shape, generator=g) > mask_ratio).float()
            mask_input = mask_orig * rand_mask
            x_input = x * mask_input
            x_imp, _ = model.saits(x_input, mask_input)
            if use_csdi:  # refinamiento opcional del Equipo 6 (media de ensamble para no meter ruido)
                refs = []
                for k in range(10):
                    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1000+k))
                    t = torch.zeros((x.shape[0],)).long()
                    pred_noise = model.csdi(noise, t, x_imp)
                    refs.append(x_imp + (noise - pred_noise) * 0.1)
                x_imp = torch.stack(refs).mean(0)
            eval_mask = (mask_orig == 1) & (rand_mask == 0)
            if eval_mask.sum() == 0: continue
            x_phys  = denorm(x.numpy(), scaler)
            xi_phys = denorm(x_imp.numpy(), scaler)
            m = eval_mask.numpy().astype(bool)
            all_real.append(x_phys[m]); all_imp.append(xi_phys[m])
            # física/química sobre las celdas imputadas del batch completo
            pm25 = xi_phys[:, :, FEATURES.index('PM2.5')]
            pm10 = xi_phys[:, :, FEATURES.index('PM10')]
            phys_flags.append((pm25 > pm10).mean())
            chem_pairs.append((xi_phys[:, :, FEATURES.index('NO2')].ravel(),
                               xi_phys[:, :, FEATURES.index('O3')].ravel()))
    y_true = np.concatenate(all_real); y_pred = np.concatenate(all_imp)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    nz = y_true > 1.0
    mre = float(np.mean(np.abs(y_true[nz]-y_pred[nz]) / y_true[nz]) * 100)
    pear = pearsonr(y_true, y_pred)[0]
    chem = pearsonr(np.concatenate([c[0] for c in chem_pairs]),
                    np.concatenate([c[1] for c in chem_pairs]))[0]
    rep = {"tag": tag, "n_celdas_evaluadas": int(len(y_true)), "MAE": round(mae,4),
           "RMSE": round(rmse,4), "MRE_pct": round(mre,2), "R2": round(r2,4),
           "Pearson": round(pear,4), "viol_fisica_PM_pct": round(float(np.mean(phys_flags))*100,2),
           "quimica_NO2_O3_corr": round(float(chem),4)}
    log(f"AUDITORÍA {tag}: {rep}")
    return rep

# ------------------------------------------------------------------ imputación final (SAITS, determinista)
def impute_full(model, stations, data_list, full_idx, scaler, config):
    model.eval()
    L = config['seq_len']
    rows = []
    stats = {}
    with torch.no_grad():
        for si, st in enumerate(stations):
            arr = data_list[si]
            n = len(arr)
            filled = arr.copy()
            starts = list(range(0, n - L + 1, L))
            if starts[-1] != n - L: starts.append(n - L)  # cola
            for s in starts:
                window = arr[s:s+L]
                x = torch.from_numpy(np.nan_to_num(window, nan=0.0)).float().unsqueeze(0)
                m = torch.from_numpy((~np.isnan(window)).astype(np.float32)).unsqueeze(0)
                x_filled, _ = model.saits(x, m)
                out = x_filled.squeeze(0).numpy()
                sel = np.isnan(filled[s:s+L])
                seg = filled[s:s+L]; seg[sel] = out[sel]; filled[s:s+L] = seg
            phys = denorm(filled, scaler)
            neg = (phys < 0).sum()
            phys = np.clip(phys, 0, None)  # sin concentraciones negativas
            was_nan = np.isnan(arr)
            stats[st] = {"celdas_imputadas": int(was_nan.sum()),
                         "pct_imputado": round(float(was_nan.mean())*100, 2),
                         "negativos_recortados": int(neg)}
            dfw = pd.DataFrame(phys, index=full_idx, columns=FEATURES)
            dfl = dfw.reset_index(names="date").melt(id_vars="date", var_name="parametro", value_name="valor")
            dfl["estacion"] = st
            rows.append(dfl)
    out = pd.concat(rows, ignore_index=True)[["date","estacion","parametro","valor"]]
    out["valor"] = out["valor"].round(4)
    log(f"Imputación completa: {json.dumps(stats, ensure_ascii=False)}")
    return out, stats

# ------------------------------------------------------------------ agregación (réplica del esquema del reto)
def aggregate_like_reto(hourly_long):
    agg_ref = pd.read_csv(f"{DATA}/datos_aggregados_dia_estacion_franja_imputado.csv", parse_dates=["date"])
    clase_map = agg_ref[["date","estacion","franja_horaria","clase"]].drop_duplicates()
    d = hourly_long.copy()
    d["hora"] = d["date"].dt.hour
    d["dia"] = d["date"].dt.normalize()
    d["franja_horaria"] = np.where(d["hora"].isin([7,8]), "pico_7_9",
                           np.where(d["hora"].isin([10,11]), "fuera_pico_10_12", None))
    d = d[d["franja_horaria"].notna()]
    wide = d.pivot_table(index=["dia","estacion","franja_horaria"], columns="parametro",
                         values="valor", aggfunc="mean").reset_index()
    wide = wide.rename(columns={"dia":"date"})
    out = clase_map.merge(wide, on=["date","estacion","franja_horaria"], how="left")
    out = out[["date","estacion","franja_horaria","clase"] + FEATURES]
    return out.sort_values(["date","estacion","franja_horaria"]).reset_index(drop=True)

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    log("=== MIMA sobre datos del reto: inicio ===")
    stations, data_list, full_idx, scaler = prepare_data()
    train_idx = build_train_indices(data_list, CONFIG['seq_len'], CONFIG['train_stride'])
    log(f"Ventanas de entrenamiento (stride {CONFIG['train_stride']}, filtro >20% obs): {len(train_idx)}")
    ds = LazyAirQualityDataset(data_list, train_idx, CONFIG['seq_len'])
    gen = torch.Generator().manual_seed(2026)
    dl = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True, generator=gen, num_workers=0)

    model, hist = train_scale_model(dl, CONFIG)
    torch.save(model.state_dict(), f"{OUT}/mima_pato_model.pt")
    json.dump(hist, open(f"{OUT}/mima_loss_hist.json","w"))
    log("Modelo guardado.")

    dl_eval = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True,
                         generator=torch.Generator().manual_seed(99), num_workers=0)
    rep_saits = audit(model, dl_eval, scaler, CONFIG, tag="SAITS")
    dl_eval2 = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=True,
                          generator=torch.Generator().manual_seed(99), num_workers=0)
    rep_csdi = audit(model, dl_eval2, scaler, CONFIG, use_csdi=True, tag="SAITS+CSDI(ens10)")
    json.dump({"saits": rep_saits, "saits_csdi": rep_csdi},
              open(f"{OUT}/mima_auditoria.json","w"), ensure_ascii=False, indent=2)

    hourly, stats = impute_full(model, stations, data_list, full_idx, scaler, CONFIG)
    hourly.to_csv(f"{OUT}/datos_sima_imputados_MIMA.csv", index=False)
    json.dump(stats, open(f"{OUT}/mima_imputacion_stats.json","w"), ensure_ascii=False, indent=2)

    agg = aggregate_like_reto(hourly)
    agg.to_csv(f"{OUT}/datos_aggregados_dia_estacion_franja_MIMA.csv", index=False)
    log(f"Agregado MIMA: {agg.shape} | NaN restantes: {int(agg[FEATURES].isna().sum().sum())}")
    log("=== MIMA: FIN ===")
