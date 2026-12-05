# Databricks notebook source
# MAGIC %md
# MAGIC # Avaliacao da aderencia do modelo as medicoes (metricas, recortes e hipoteses)
# MAGIC
# MAGIC Calcula, a partir da camada gold, as metricas da Secao 4.3 do TCC:
# MAGIC - **razao de somas** (soma medida / soma esperada), metrica principal, no
# MAGIC   mesmo formato do PR da IEC 61724-1, com a sensibilidade ao modelo de
# MAGIC   transposicao, ao modelo de temperatura e a fonte de irradiancia;
# MAGIC - **MBE e RMSE**, absolutos e normalizados pela media medida, em base
# MAGIC   horaria, diaria e mensal; **correlacao** com e sem as horas noturnas;
# MAGIC - **recortes** por hora do dia, estacao meteorologica (dez-fev verao,
# MAGIC   mar-mai outono, jun-ago inverno, set-nov primavera) e faixa de
# MAGIC   irradiancia no plano, com n e intervalo de confianca de 95% por
# MAGIC   bootstrap em blocos diarios (1.000 reamostragens);
# MAGIC - **validacao da irradiancia** do NASA POWER contra o INMET A612;
# MAGIC - **alinhamento sub-horario** em passos de 5 minutos;
# MAGIC - testes das hipoteses explicativas: *clipping*, temperatura (proxy x NOCT),
# MAGIC   sujidade (dias desde a ultima chuva) e disponibilidade diurna;
# MAGIC - verificacoes complementares citadas no texto (convencao de tempo das
# MAGIC   series, verificacao das fontes, efeito das decisoes de preparacao,
# MAGIC   quarentena diurna e noturna, estados do rastreador, PR e Atlas);
# MAGIC - verificacoes do nivel da razao (relogio, geometria, Erbs, canais fixos,
# MAGIC   bootstrap em blocos de 7 dias, clipping, temperatura com vento e orcamento de perdas);
# MAGIC - sensibilidade da correlacao a erros de nivel e de forma, nas mesmas horas,
# MAGIC   e decomposicao do erro quadratico medio de Murphy (1988).
# MAGIC
# MAGIC Todas as tabelas de saida comecam com `avaliacao_` na gold e alimentam as
# MAGIC figuras do notebook 10 e os numeros do texto.

# COMMAND ----------

# MAGIC %pip install pvlib==0.11.2 --quiet

# COMMAND ----------

import json, numpy as np, pandas as pd, pvlib
GOLD = "fotovoltaica_ifes.gold"
rng = np.random.default_rng(20261120)
EST = {12: "verao", 1: "verao", 2: "verao", 3: "outono", 4: "outono", 5: "outono",
       6: "inverno", 7: "inverno", 8: "inverno", 9: "primavera", 10: "primavera", 11: "primavera"}
saida = {}

ch = spark.table(f"{GOLD}.fato_energia_canal_hora").toPandas()
ch["hora_local"] = pd.to_datetime(ch.hora_local)
eq = spark.table(f"{GOLD}.dim_equipamento").toPandas()[["id_equipamento", "estrutura"]]
ch = ch.merge(eq, on="id_equipamento")
inc = ch[ch.incluir_aderencia].copy()
inc["data"] = inc.hora_local.dt.normalize()
inc["hl"] = inc.hora_local.dt.hour
inc["estacao"] = inc.hora_local.dt.month.map(EST)


def razao_ic(df, col_esp="energia_esperada_wh", B=1000):
    """Razao de somas e IC 95% por bootstrap em blocos diarios."""
    d = df.groupby("data")[["energia_medida_wh", col_esp]].sum()
    if len(d) == 0:
        return np.nan, np.nan, np.nan, 0, 0
    m, e = d.energia_medida_wh.values, d[col_esp].values
    idx = rng.integers(0, len(d), (B, len(d)))
    boot = m[idx].sum(1) / e[idx].sum(1)
    return m.sum() / e.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), len(df), len(d)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Razao de somas global e sensibilidade

# COMMAND ----------

variantes = {"perez_noct (principal)": "esperada_perez_noct_wh", "haydavies_noct": "esperada_haydavies_noct_wh",
             "isotropico_noct": "esperada_isotropico_noct_wh", "perez_proxy_microinversor": "esperada_perez_proxy_wh",
             "inmet_perez_noct": "esperada_inmet_noct_wh"}
linhas = []
for nome, c in variantes.items():
    for est_nome, sub in [("todas", inc), ("fixa", inc[inc.estrutura == "fixa"]), ("rastreador", inc[inc.estrutura == "rastreador"])]:
        s = sub[sub[c].notna()]
        r, lo, hi, n, nd = razao_ic(s, c)
        linhas.append((nome, est_nome, r, lo, hi, n, nd))
sens = pd.DataFrame(linhas, columns=["variante", "estrutura", "razao_somas", "ic95_inf", "ic95_sup", "n_canal_horas", "n_dias"])
spark.createDataFrame(sens).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_sensibilidade")
display(sens.round(4))
saida["sensibilidade"] = sens.round(4).to_dict("records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) MBE, RMSE e correlacao (base horaria, diaria e mensal, nivel usina)
# MAGIC Base horaria: horas da usina pareadas (`flag_hora_pareada_usina`, todos os
# MAGIC canais em operacao incluidos). Base diaria: dias em que todas as horas com
# MAGIC sol tiveram todos os canais em operacao incluidos. Base mensal: soma dos
# MAGIC canal-horas incluidos.

# COMMAND ----------

uh = spark.table(f"{GOLD}.gold_incidencia_usina_hora").toPandas()
uh["hora_local"] = pd.to_datetime(uh.hora_local)


def erros(m, e, base):
    d = m - e
    return {"base": base, "n": int(len(m)), "media_medida_wh": float(m.mean()), "mbe_wh": float(d.mean()),
            "rmse_wh": float(np.sqrt((d ** 2).mean())), "nmbe_pct": float(d.mean() / m.mean() * 100),
            "nrmse_pct": float(np.sqrt((d ** 2).mean()) / m.mean() * 100),
            "correlacao": float(np.corrcoef(m, e)[0, 1]), "razao_somas": float(m.sum() / e.sum())}

par = uh[uh.flag_hora_pareada_usina]
met = [erros(par.energia_medida_wh.values, par.energia_esperada_wh.values, "horaria (horas pareadas, irradiancia no plano >= 50)")]
# dia completo: nenhuma hora diurna (poa >= 50) com canal em operacao faltando
uh["data"] = uh.hora_local.dt.normalize()
diur = uh[(uh.poa_fixa_perez_wh_m2 >= 50)]
ok_dia = diur.groupby("data").apply(lambda g: bool((g.n_canais_incluidos == g.n_canais_em_operacao).all() and (g.n_canais_incluidos > 0).all()))
dd = uh[uh.data.isin(ok_dia[ok_dia].index)].groupby("data")[["energia_medida_wh", "energia_esperada_wh"]].sum()
met.append(erros(dd.energia_medida_wh.values, dd.energia_esperada_wh.values, "diaria (dias completos)"))
mm = spark.table(f"{GOLD}.gold_incidencia_usina_mes").toPandas().dropna(subset=["energia_medida_kwh"])
mm = mm[mm.canal_horas_incluidas >= 100]
met.append(erros(mm.energia_medida_kwh.values * 1000, mm.energia_esperada_kwh.values * 1000, "mensal (meses com >= 100 canal-horas)"))
# correlacoes hora a hora: com e sem a noite (potencia total x irradiancia)
pot = spark.sql(f"""SELECT date_trunc('hour', instante_coleta_local) hora_local, avg(potencia_w) * count(DISTINCT id_equipamento) p,
                           count(*) n FROM {GOLD}.fato_potencia_5min GROUP BY 1""").toPandas()
irr = spark.table(f"{GOLD}.fato_irradiancia_hora").toPandas()
pz = pot.merge(irr, on="hora_local").merge(spark.table(f"{GOLD}.fato_irradiancia_plano_hora").select("hora_local", "poa_fixa_perez_wh_m2", "zenite_solar_graus").toPandas(), on="hora_local")
corr = {"r_potencia_ghi_24h": float(pz[["p", "ghi_wh_m2"]].corr().iloc[0, 1]),
        "r_potencia_ghi_diurno_ghi_maior_50": float(pz[pz.ghi_wh_m2 > 50][["p", "ghi_wh_m2"]].corr().iloc[0, 1]),
        "r_potencia_poa_diurno_poa_maior_50": float(pz[pz.poa_fixa_perez_wh_m2 > 50][["p", "poa_fixa_perez_wh_m2"]].corr().iloc[0, 1]),
        "r_medida_esperada_horas_pareadas": met[0]["correlacao"], "n_horas_pareadas": met[0]["n"]}
erros_df = pd.DataFrame(met)
spark.createDataFrame(erros_df).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_erros")
display(erros_df.round(3))
saida["erros"] = erros_df.round(4).to_dict("records")
saida["correlacoes"] = {k: round(v, 4) for k, v in corr.items()}
print(saida["correlacoes"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Recortes com n e IC 95% (bootstrap por dia)

# COMMAND ----------

inc["faixa_irradiancia"] = pd.cut(inc.poa_wh_m2, [50, 200, 400, 600, 800, 2000],
                                  labels=["050-200", "200-400", "400-600", "600-800", "800+"]).astype(str)
rec = []
for recorte, col in [("hora_do_dia", "hl"), ("estacao", "estacao"), ("faixa_irradiancia_plano", "faixa_irradiancia")]:
    for est_nome, sub0 in [("todas", inc), ("fixa", inc[inc.estrutura == "fixa"])]:
        for k, sub in sub0.groupby(col):
            r, lo, hi, n, nd = razao_ic(sub)
            rec.append((recorte, est_nome, str(k), r, lo, hi, n, nd))
rec = pd.DataFrame(rec, columns=["recorte", "estrutura", "categoria", "razao_somas", "ic95_inf", "ic95_sup", "n_canal_horas", "n_dias"])
spark.createDataFrame(rec).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_recortes")
display(rec.round(3))
saida["recortes"] = rec.round(4).to_dict("records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Validacao da irradiancia: NASA POWER x INMET A612
# MAGIC Horas com as duas fontes acima de 50 Wh/m²; dias com todas as horas de sol
# MAGIC registradas no INMET; mensal pela media diaria desses dias. As bases
# MAGIC horaria e diaria sao repetidas sem maio a agosto de 2021 (anomalia da estacao). A
# MAGIC climatologia do Atlas (global horizontal) entra como terceira referencia.

# COMMAND ----------

v = irr.dropna(subset=["ghi_inmet_wh_m2"]).copy()
v["hora_local"] = pd.to_datetime(v.hora_local)
vh = v[(v.ghi_wh_m2 > 50) & (v.ghi_inmet_wh_m2 > 50)]
val = [erros(vh.ghi_inmet_wh_m2.values, vh.ghi_wh_m2.values, "NASA x INMET horaria (ambas > 50 Wh/m2)")]
ir2 = irr.copy(); ir2["hora_local"] = pd.to_datetime(ir2.hora_local); ir2["data"] = ir2.hora_local.dt.normalize()
sol = ir2[ir2.ghi_ceu_claro_wh_m2 > 0]
g = sol.groupby("data").agg(nasa=("ghi_wh_m2", "sum"), inmet=("ghi_inmet_wh_m2", "sum"), n=("ghi_wh_m2", "size"), ni=("ghi_inmet_wh_m2", "count"))
g = g[g.ni == g.n]
val.append(erros(g.inmet.values, g.nasa.values, "NASA x INMET diaria (dias completos no INMET)"))
ANOM = ["2021-05", "2021-06", "2021-07", "2021-08"]  # periodo anomalo da estacao (Secao 4.3.6)
vh2 = vh[~vh.hora_local.dt.strftime("%Y-%m").isin(ANOM)]
val.append(erros(vh2.ghi_inmet_wh_m2.values, vh2.ghi_wh_m2.values, "NASA x INMET horaria (ambas > 50 Wh/m2), sem mai-ago/2021"))
g2 = g[~g.index.strftime("%Y-%m").isin(ANOM)]
val.append(erros(g2.inmet.values, g2.nasa.values, "NASA x INMET diaria (dias completos no INMET), sem mai-ago/2021"))
val_df = pd.DataFrame(val)
gm = g.groupby(g.index.to_period("M")).agg(nasa=("nasa", "mean"), inmet=("inmet", "mean"), dias=("n", "size"))
gm["razao_nasa_inmet"] = gm.nasa / gm.inmet
atl = spark.sql(f"SELECT mes, valor_kwh_m2_dia FROM {GOLD}.ref_climatologia_mes WHERE fonte = 'atlas_labren_2017' AND camada = 'global_horizontal'").toPandas().set_index("mes")
gm["atlas_kwh_m2_dia"] = [atl.loc[p.month, "valor_kwh_m2_dia"] for p in gm.index]
gm = gm.reset_index().rename(columns={"data": "mes_referencia"})
gm["mes_referencia"] = gm.mes_referencia.astype(str)
gm[["nasa", "inmet"]] = gm[["nasa", "inmet"]] / 1000
spark.createDataFrame(gm).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_nasa_inmet_mes")
spark.createDataFrame(val_df).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_nasa_inmet")
display(val_df.round(3)); display(gm.round(3))
saida["nasa_inmet"] = val_df.round(4).to_dict("records")
saida["nasa_inmet_mes"] = gm.round(3).to_dict("records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Alinhamento temporal
# MAGIC (a) Deslocamento da serie de 5 min da usina em passos de 5 min (-30 a +30
# MAGIC min), reagregada por hora e comparada com a energia esperada horaria (que
# MAGIC segue a convencao do NASA POWER, inicio da hora): se houvesse descompasso
# MAGIC sub-horario, o erro seria minimo fora do deslocamento zero. (b) Em dias
# MAGIC claros, centroide da geracao dos modulos fixos comparado com o meio-dia
# MAGIC solar calculado; e inicio/fim da geracao comparados com nascer/por do sol.

# COMMAND ----------

p5 = spark.sql(f"""SELECT f.id_equipamento, f.instante_coleta_local t, f.potencia_w
                   FROM {GOLD}.fato_potencia_5min f JOIN {GOLD}.dim_equipamento e USING (id_equipamento)
                   WHERE e.estrutura = 'fixa'""").toPandas()
p5["t"] = pd.to_datetime(p5.t)
esp_fix = ch[(ch.estrutura == "fixa") & ch.incluir_aderencia][["id_equipamento", "hora_local", "energia_esperada_wh"]]
ali = []
for k in range(-6, 7):
    q = p5.assign(h=(p5.t + pd.Timedelta(minutes=5 * k)).dt.floor("h"))
    hh = q.groupby(["id_equipamento", "h"]).agg(n=("potencia_w", "size"), m=("potencia_w", "mean")).reset_index()
    hh = hh[hh.n == 12].merge(esp_fix, left_on=["id_equipamento", "h"], right_on=["id_equipamento", "hora_local"])
    d = hh.m - hh.energia_esperada_wh
    hh["hl"] = hh.h.dt.hour
    manha = hh[hh.hl < 10]; tarde = hh[hh.hl >= 14]
    ali.append((5 * k, float(np.sqrt((d ** 2).mean())), float(np.corrcoef(hh.m, hh.energia_esperada_wh)[0, 1]),
                float(manha.m.sum() / manha.energia_esperada_wh.sum()), float(tarde.m.sum() / tarde.energia_esperada_wh.sum()), len(hh)))
ali = pd.DataFrame(ali, columns=["deslocamento_min", "rmse_wh", "correlacao", "razao_manha_ate_10h", "razao_tarde_desde_14h", "n"])
spark.createDataFrame(ali).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_alinhamento")
display(ali.round(4))
saida["alinhamento"] = ali.round(4).to_dict("records")

U = spark.table(f"{GOLD}.dim_usina").toPandas().iloc[0]
loc = pvlib.location.Location(U.latitude, U.longitude, "Etc/GMT+3", U.altitude_m)
dia_claro = ir2.groupby("data").apply(lambda x: x.ghi_wh_m2.sum() / max(x.ghi_ceu_claro_wh_m2.sum(), 1))
claros = set(dia_claro[dia_claro >= 0.75].index)
fx = p5.groupby("t").potencia_w.sum()
cen = []
for d, s in fx.groupby(fx.index.normalize()):
    if d not in claros or s.sum() < 2000:
        continue
    tt = pd.date_range(d, periods=1440, freq="min", tz="Etc/GMT+3")
    el = loc.get_solarposition(tt).apparent_elevation
    meio_dia = el.idxmax(); nasc = el[el > 0].index.min(); por = el[el > 0].index.max()
    h = s.index.hour + s.index.minute / 60
    cen_h = (h * s.clip(lower=0)).sum() / s.clip(lower=0).sum()
    ger = s[s > 5]
    cen.append((d.date(), (cen_h - (meio_dia.hour + meio_dia.minute / 60)) * 60,
                (ger.index.min().hour * 60 + ger.index.min().minute) - (nasc.hour * 60 + nasc.minute),
                (por.hour * 60 + por.minute) - (ger.index.max().hour * 60 + ger.index.max().minute)))
cen = pd.DataFrame(cen, columns=["data", "centroide_menos_meio_dia_solar_min", "inicio_geracao_menos_nascer_min", "por_do_sol_menos_fim_geracao_min"])
spark.createDataFrame(cen).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_centroide_dias_claros")
saida["centroide"] = {"dias_claros": len(cen), **cen.drop(columns="data").median().round(1).to_dict()}
print(saida["centroide"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Hipoteses explicativas
# MAGIC - **Clipping**: proporcao de leituras no teto de saida do canal.
# MAGIC - **Temperatura**: temperatura de celula (NOCT, com a T2M) x temperatura
# MAGIC   reportada pelo microinversor, por estacao, nas horas com sol.
# MAGIC - **Sujidade**: razao diaria (fixos) em funcao dos dias desde a ultima
# MAGIC   chuva >= 5 mm no INMET; se a sujeira pesasse, a razao cairia com os dias secos.

# COMMAND ----------

clip = spark.sql(f"""SELECT count_if(flag_potencia_no_teto) no_teto, count_if(potencia_w > 0) com_geracao,
                     count_if(flag_potencia_no_teto) / count_if(potencia_w > 0) AS fracao
                     FROM {GOLD}.fato_potencia_5min WHERE NOT flag_canal_sem_modulo""").toPandas().iloc[0].to_dict()
saida["clipping"] = {k: float(v) for k, v in clip.items()}

tt = inc[inc.temperatura_microinversor_c.notna()]
temp = tt.groupby("estacao").agg(t_microinversor=("temperatura_microinversor_c", "mean"), t_celula_noct=("temperatura_celula_noct_c", "mean"),
                                 t_ar=("temperatura_ar_c", "mean"), n=("hl", "size"))
temp.loc["todas"] = [tt.temperatura_microinversor_c.mean(), tt.temperatura_celula_noct_c.mean(), tt.temperatura_ar_c.mean(), len(tt)]
temp["r_proxy_noct"] = np.nan
temp.loc["todas", "r_proxy_noct"] = tt[["temperatura_microinversor_c", "temperatura_celula_noct_c"]].corr().iloc[0, 1]
temp = temp.reset_index()
spark.createDataFrame(temp).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_temperatura")
display(temp.round(2))
saida["temperatura"] = temp.round(3).to_dict("records")

chuva = ir2.groupby("data").precipitacao_inmet_mm.sum(min_count=1)
fxd = inc[inc.estrutura == "fixa"].groupby("data")[["energia_medida_wh", "energia_esperada_wh"]].sum()
fxd = fxd[fxd.energia_esperada_wh > 1000]
ultima = None; dias_sec = {}
for d in pd.date_range(chuva.index.min(), chuva.index.max(), freq="D"):
    if chuva.get(d, np.nan) >= 5:
        ultima = d
    dias_sec[d] = (d - ultima).days if ultima is not None else np.nan
fxd["dias_desde_chuva"] = [dias_sec.get(d, np.nan) for d in fxd.index]
fxd = fxd.dropna()
fxd["classe"] = pd.cut(fxd.dias_desde_chuva, [-1, 2, 7, 14, 1000], labels=["0-2", "3-7", "8-14", "15+"]).astype(str)
suj = fxd.groupby("classe").apply(lambda g: pd.Series({"razao_somas": g.energia_medida_wh.sum() / g.energia_esperada_wh.sum(), "n_dias": len(g)})).reset_index()
suj["r_spearman_razao_diaria_x_dias_secos"] = float(pd.Series(fxd.energia_medida_wh / fxd.energia_esperada_wh).corr(fxd.dias_desde_chuva, method="spearman"))
spark.createDataFrame(suj).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_sujidade")
display(suj.round(3))
saida["sujidade"] = suj.round(4).to_dict("records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7) Completude e disponibilidade restritas ao periodo diurno

# COMMAND ----------

disp = spark.sql(f"""
WITH sol AS (SELECT hora_local FROM {GOLD}.fato_irradiancia_plano_hora WHERE zenite_solar_graus < 90),
dias AS (SELECT DISTINCT date(instante_coleta_local) d FROM {GOLD}.fato_potencia_5min),
periodo AS (SELECT count(*) AS horas_sol FROM sol WHERE date(hora_local) BETWEEN (SELECT min(d) FROM dias) AND (SELECT max(d) FROM dias))
SELECT f.id_microinversor, count(*) AS leituras_diurnas, (SELECT horas_sol FROM periodo) * 12 AS leituras_diurnas_possiveis,
       count(*) / ((SELECT horas_sol FROM periodo) * 12) AS disponibilidade_diurna
FROM {GOLD}.fato_potencia_5min f JOIN sol ON date_trunc('hour', f.instante_coleta_local) = sol.hora_local
WHERE f.canal = 'A' GROUP BY 1 ORDER BY disponibilidade_diurna DESC
""").toPandas()
spark.createDataFrame(disp).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_disponibilidade_diurna")
display(disp)
saida["disponibilidade_diurna"] = disp.round(4).to_dict("records")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8) Verificacoes complementares citadas no texto
# MAGIC Grava em `avaliacao_verificacoes` (grupo, indicador, valor, n, definicao) os
# MAGIC numeros do texto que nao estao nas tabelas anteriores, cada um com a sua
# MAGIC definicao: convencao de tempo das series horarias, verificacao preliminar das
# MAGIC fontes com o canal A, correlacoes entre potencia e irradiacao, efeito das
# MAGIC decisoes de preparacao sobre a razao, quarentena diurna e noturna, estados do
# MAGIC rastreador por periodo, razao de desempenho (PR) e coerencia entre o Atlas e a
# MAGIC climatologia do NASA POWER.

# COMMAND ----------

V = []
def reg(grupo, indicador, valor, n, definicao):
    V.append({"grupo": grupo, "indicador": indicador, "valor": float(valor), "n": int(n), "definicao": definicao})

# 8.1 Convencao de tempo: NASA POWER (ceu claro) e INMET (dias claros) contra o ceu claro de Ineichen (pvlib)
U = spark.table(f"{GOLD}.dim_usina").toPandas().iloc[0]
ir = spark.table(f"{GOLD}.fato_irradiancia_hora").select("hora_utc", "hora_local", "ghi_ceu_claro_wh_m2", "ghi_inmet_wh_m2").toPandas()
ir["hora_utc"] = pd.to_datetime(ir.hora_utc, utc=True)
ir["hora_local"] = pd.to_datetime(ir.hora_local)
loc = pvlib.location.Location(U.latitude, U.longitude, altitude=U.altitude_m)
t1 = pd.date_range(ir.hora_utc.min() - pd.Timedelta("3h"), ir.hora_utc.max() + pd.Timedelta("3h"), freq="1min", tz="UTC")
ineichen = loc.get_clearsky(t1, model="ineichen")["ghi"].resample("1h", label="left", closed="left").mean()  # media em [h, h+1)
conv = {"inicio": 0, "fim": 1}  # rotulo h = inicio [h, h+1) ou fim [h-1, h) do intervalo
ns = ir.set_index("hora_utc").ghi_ceu_claro_wh_m2
for nome, d in conv.items():
    ref = ineichen.shift(d).reindex(ns.index)
    ok = ns.notna() & ref.notna() & ((ns > 0) | (ref > 0))
    reg("convencao_tempo", f"nasa_ceu_claro_rotulo_{nome}_r", np.corrcoef(ns[ok], ref[ok])[0, 1], ok.sum(),
        f"Correlacao horaria entre a GHI de ceu claro do NASA POWER (UTC) e a media de Ineichen (pvlib) supondo o rotulo como {nome} do intervalo")
    reg("convencao_tempo", f"nasa_ceu_claro_rotulo_{nome}_rmse_wh", np.sqrt(((ns[ok] - ref[ok]) ** 2).mean()), ok.sum(), "RMSE horario da mesma comparacao (Wh/m2)")
# INMET: a gold guarda a serie ja rotulada pelo inicio da hora; o rotulo original da estacao e o da gold + 1 h
inm = ir.set_index("hora_utc").ghi_inmet_wh_m2
inm_orig = pd.Series(inm.values, index=inm.index + pd.Timedelta("1h"))
dia_loc = ir.set_index("hora_utc").hora_local.dt.date
ref0 = ineichen.reindex(inm.index)
tab = pd.DataFrame({"g": inm, "c": ref0, "dia": dia_loc})
sol_h = tab[tab.c > 0]
dd = sol_h.groupby("dia").agg(g=("g", "sum"), c=("c", "sum"), falta=("g", lambda s: s.isna().sum()))
claros = dd[(dd.falta == 0) & (dd.g >= 0.75 * dd.c)].index
for nome, d in conv.items():
    ref = ineichen.shift(d).reindex(inm_orig.index)
    m = pd.Series(inm_orig.index.tz_convert("America/Sao_Paulo").date, index=inm_orig.index).isin(claros) & inm_orig.notna() & ((inm_orig > 0) | (ref > 0))
    reg("convencao_tempo", f"inmet_dias_claros_rotulo_original_{nome}_r", np.corrcoef(inm_orig[m], ref[m])[0, 1], len(claros),
        f"Correlacao horaria entre a radiacao global do INMET A612 com o rotulo original e Ineichen, supondo o rotulo como {nome} do intervalo; n = dias claros (todas as horas com sol com dado e soma diaria >= 75% de Ineichen)")

# 8.2 Verificacao preliminar das fontes: energia do canal A x GHI do NASA POWER, sem exigir horas completas
pa = spark.sql(f"""SELECT date_trunc('hour', instante_coleta_local) hora_local, sum(potencia_w) * 5 / 60 e_wh, count(*) n
                   FROM {GOLD}.fato_potencia_5min WHERE canal = 'A' GROUP BY 1""").toPandas()
pa["hora_local"] = pd.to_datetime(pa.hora_local)
gh = spark.table(f"{GOLD}.fato_irradiancia_hora").select("hora_local", "ghi_wh_m2").toPandas(); gh["hora_local"] = pd.to_datetime(gh.hora_local)
zn = spark.table(f"{GOLD}.fato_irradiancia_plano_hora").select("hora_local", "zenite_solar_graus").toPandas(); zn["hora_local"] = pd.to_datetime(zn.hora_local)
for nome, desl in [("utc-3", 0), ("utc-2", -1), ("utc-4", 1)]:
    g2 = gh.assign(hora_local=gh.hora_local + pd.Timedelta(hours=desl))
    x = pa.merge(g2, on="hora_local"); x = x[x.ghi_wh_m2 > 0]
    reg("verificacao_fontes", f"r_horaria_canal_a_ghi_{nome}", np.corrcoef(x.e_wh, x.ghi_wh_m2)[0, 1], len(x),
        f"Correlacao horaria entre a energia do canal A dos 4 microinversores (leituras disponiveis, sem exigir hora completa) e a GHI do NASA POWER, horas com GHI > 0, medicoes tratadas como {nome}")
x = pa.merge(gh, on="hora_local").merge(zn, on="hora_local"); x["dia"] = x.hora_local.dt.date
pos = zn[zn.zenite_solar_graus < 90].assign(dia=zn.hora_local.dt.date).groupby("dia").size() * 12 * 4
gd = gh.assign(dia=gh.hora_local.dt.date).groupby("dia").ghi_wh_m2.sum()
xd = x[x.zenite_solar_graus < 90].groupby("dia").agg(e_wh=("e_wh", "sum"), n=("n", "sum")).join(gd).join(pos.rename("pos"))
xd = xd[xd.n >= 0.9 * xd.pos]
reg("verificacao_fontes", "r_diaria_canal_a_ghi", np.corrcoef(xd.e_wh, xd.ghi_wh_m2)[0, 1], len(xd),
    "Correlacao diaria entre a energia do canal A e a GHI diaria do NASA POWER, dias com pelo menos 90% das leituras diurnas do canal A")

# 8.3 Correlacoes entre potencia total e irradiacao (Secao 4.3.3)
for k, v in corr.items():
    if k.startswith("r_potencia"):
        reg("correlacoes", k, v, 0, "Correlacao horaria entre a potencia total (media das leituras x numero de equipamentos) e a irradiacao; ver secao 1")

# 8.4 Efeito das decisoes de preparacao sobre a razao de somas
hc = ch[ch.hora_completa].copy()
ia = hc.incluir_aderencia
esp_ghi = hc.energia_esperada_wh * hc.ghi_wh_m2 / hc.poa_wh_m2.where(hc.poa_wh_m2 > 0)
canal_a = hc.id_equipamento.str.endswith("-A")
rast = hc.id_equipamento.str.startswith("403000261021")
sem_trat = (hc.poa_wh_m2 >= 50) & ~hc.canal_sem_geracao_no_dia
reg("decisoes_preparacao", "razao_modelo_principal", hc.energia_medida_wh[ia].sum() / hc.energia_esperada_wh[ia].sum(), ia.sum(), "Razao de somas nas canal-horas incluidas")
reg("decisoes_preparacao", "razao_so_canal_a_medido", hc.energia_medida_wh[ia & canal_a].sum() / hc.energia_esperada_wh[ia].sum(), ia.sum(), "Energia medida so do canal A; esperada de todos os modulos")
reg("decisoes_preparacao", "razao_ghi_no_lugar_da_poa", hc.energia_medida_wh[ia].sum() / esp_ghi[ia].sum(), ia.sum(), "Esperada reescalada por GHI/POA (temperatura de celula mantida)")
reg("decisoes_preparacao", "razao_rastreador_principal", hc.energia_medida_wh[ia & rast].sum() / hc.energia_esperada_wh[ia & rast].sum(), (ia & rast).sum(), "Canais do rastreador, modelo principal")
reg("decisoes_preparacao", "razao_rastreador_sem_excluir_travado", hc.energia_medida_wh[sem_trat & rast].sum() / hc.energia_esperada_wh[sem_trat & rast].sum(), (sem_trat & rast).sum(),
    "Canais do rastreador incluindo os dias travados ou indeterminados (hora completa, POA >= 50, canal gerando)")

# 8.5 Quarentena diurna e noturna (zenite no meio da hora; horas fora da tabela horaria contam como noite)
qd = spark.sql(f"""SELECT CASE WHEN z.zenite_solar_graus < 90 THEN 'dia' ELSE 'noite' END periodo, count(*) n
                  FROM fotovoltaica_ifes.silver.usina_geracao_quarentena q
                  LEFT JOIN {GOLD}.fato_irradiancia_plano_hora z ON date_trunc('hour', q.instante_coleta_local) = z.hora_local
                  WHERE q.motivo_quarentena = 'equipamento_sem_leitura' GROUP BY 1""").toPandas().set_index("periodo").n
for p_, n_ in qd.items():
    reg("quarentena", f"equipamento_sem_leitura_{p_}", n_, n_, "Linhas em quarentena por falta de potencia, por periodo do dia")

# 8.6 Estados do rastreador classificados (sem heranca), por periodo
er = spark.table(f"{GOLD}.estado_rastreador_dia").toPandas(); er = er[~er.estado_inferido]; er["data"] = pd.to_datetime(er.data)
def conta(est, ini=None, fim=None):
    s = er[er.estado == est]
    if ini: s = s[(s.data >= ini) & (s.data <= fim)]
    return len(s)
for est, ini, fim in [("parado_referencia", None, None), ("parado_referencia", "2020-11-01", "2021-02-28"),
                      ("rastreando", None, None), ("rastreando", "2021-03-01", "2021-08-31"),
                      ("travado_oeste", None, None), ("travado_oeste", "2021-12-01", "2022-02-28"), ("travado_oeste", "2021-05-01", "2021-07-31"),
                      ("rastreando", "2021-09-01", "2021-11-30"), ("parado_referencia", "2021-09-01", "2021-11-30"), ("travado_oeste", "2021-09-01", "2021-11-30")]:
    n_ = conta(est, ini, fim)
    reg("rastreador", f"{est}_{ini or 'todo'}_{fim or 'periodo'}", n_, n_, "Dias classificados no estado (sem dias herdados)")

# 8.7 Razao de desempenho (IEC 61724-1) nas canal-horas incluidas
de = spark.table(f"{GOLD}.dim_equipamento").select("id_equipamento", "potencia_nominal_modulo_wp", "coef_temp_potencia_pct_c").toPandas()
pr = inc.merge(de, on="id_equipamento")
pr["yr"] = pr.poa_wh_m2 / 1000 * pr.potencia_nominal_modulo_wp
pr["yr_t"] = pr.yr * (1 + pr.coef_temp_potencia_pct_c / 100 * (pr.temperatura_celula_noct_c - 25))
for nome, s in [("todas", pr), ("fixa", pr[pr.estrutura == "fixa"]), ("rastreador", pr[pr.estrutura == "rastreador"])]:
    reg("pr", f"pr_{nome}", s.energia_medida_wh.sum() / s.yr.sum(), len(s), "Energia medida / (H_POA / 1000 x Wp)")
    reg("pr", f"pr_corrigida_temperatura_{nome}", s.energia_medida_wh.sum() / s.yr_t.sum(), len(s), "PR com Y_r corrigido pela temperatura NOCT")

# 8.8 Atlas (LABREN) x climatologia do NASA POWER, GHI mensal
cl = spark.table(f"{GOLD}.ref_climatologia_mes").toPandas()
a = cl[(cl.fonte == "atlas_labren_2017") & (cl.camada == "global_horizontal")].set_index("mes").valor_kwh_m2_dia
nclim = cl[(cl.fonte == "nasa_power_2001_2020") & (cl.camada == "global_horizontal")].set_index("mes").valor_kwh_m2_dia
reg("atlas", "dif_mensal_maxima_pct", ((a / nclim - 1).abs() * 100).max(), 12, "Maior diferenca mensal absoluta entre Atlas e climatologia NASA (%)")
reg("atlas", "dif_media_anual_pct", (a.mean() / nclim.mean() - 1) * 100, 12, "Diferenca entre as medias anuais (%)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9) Verificacoes do nivel da razao, da geometria, da sazonalidade e do clipping
# MAGIC Acrescenta a `avaliacao_verificacoes`: teste do relogio, canais fixos entre si,
# MAGIC rastreador contra a media dos fixos, bootstrap em blocos de 7 dias, clipping nas
# MAGIC horas de alta irradiacao, modelos de temperatura com vento (Faiman e SAPM),
# MAGIC cenarios do orcamento de perdas e limite fisico do INMET em mai-ago/2021.
# MAGIC Grava tambem `avaliacao_geometria` (inclinacao, azimute e decomposicao de Erbs,
# MAGIC modulos fixos) e `avaliacao_canal_estacao` (razao por canal e por estacao).
# MAGIC A secao 10 confere os dados com os relatorios de comissionamento do rastreador
# MAGIC (versao do microinversor, inicio da operacao, energia diaria) e revisa o orcamento.

# COMMAND ----------

rng2 = np.random.default_rng(20261204)
de2 = spark.table(f"{GOLD}.dim_equipamento").toPandas().set_index("id_equipamento")

# 9.1 Teste do relogio: instante de coleta (nome do arquivo) - horario de reporte do equipamento
rel = spark.sql(f"""SELECT (unix_timestamp(instante_coleta_local) - unix_timestamp(reporting_time_equipamento_local)) / 60 d
                    FROM {GOLD}.fato_potencia_5min WHERE canal = 'A' AND potencia_w > 0
                    AND NOT flag_horario_reporte_congelado AND instante_coleta_local < '2021-10-01'""").toPandas().d.astype(float)
for q in [10, 50, 90]:
    reg("relogio", f"coleta_menos_reporte_p{q}_min", np.percentile(rel, q), len(rel),
        "Instante de coleta (nome do arquivo) menos horario de reporte, canal A ativo, sem reporte congelado, antes de out/2021 (min)")

# 9.2 Canais fixos entre si e rastreador contra a media dos fixos (energia por Wp)
hc2 = ch[ch.hora_completa & ~ch.canal_sem_geracao_no_dia & (ch.poa_wh_m2 >= 50)].copy()
hc2["ewp"] = hc2.energia_medida_wh / hc2.id_equipamento.map(de2.potencia_nominal_modulo_wp)
pf = hc2[hc2.estrutura == "fixa"].pivot_table(index="hora_local", columns="id_equipamento", values="ewp").dropna()
for c_, v_ in (pf.sum() / pf.sum().mean()).items():
    reg("canais_fixos", f"energia_por_wp_relativa_{c_}", v_, len(pf), "Energia por Wp do canal / media dos 4 canais fixos, horas com os 4 completos")
er2 = spark.table(f"{GOLD}.estado_rastreador_dia").toPandas(); er2["data"] = pd.to_datetime(er2.data)
dias_par = er2[(er2.estado == "parado_referencia") & ~er2.estado_inferido].data
hp = hc2[hc2.hora_local.dt.normalize().isin(dias_par)]
fxm = hp[hp.estrutura == "fixa"].groupby("hora_local").ewp.mean()
ra_ = hp[hp.id_equipamento == "403000261021-A"].set_index("hora_local").ewp
jj = pd.concat([fxm.rename("f"), ra_.rename("r")], axis=1, sort=True).dropna()
reg("rastreador", "parado_canal_a_sobre_media_fixos_por_wp", jj.r.sum() / jj.f.sum(), len(jj),
    "Dias classificados como parado na referencia: energia por Wp do canal A do rastreador / media dos fixos")

# 9.3 Bootstrap em blocos de 7 dias (alem do diario das secoes 1 e 3)
def ic_blocos(df, col="energia_esperada_wh", B=1000, bloco=7):
    d = df.groupby(df.hora_local.dt.normalize())[["energia_medida_wh", col]].sum().sort_index()
    m, e = d.energia_medida_wh.values, d[col].values; n = len(d); nb = int(np.ceil(n / bloco))
    st = rng2.integers(0, n - bloco + 1, (B, nb))
    idx = (st[:, :, None] + np.arange(bloco)[None, None, :]).reshape(B, -1)[:, :n]
    bt = m[idx].sum(1) / e[idx].sum(1)
    return m.sum() / e.sum(), np.percentile(bt, 2.5), np.percentile(bt, 97.5), len(df), n
inc["estacao"] = inc.hora_local.dt.month.map(EST)
for nome, s_ in [("todas_todo_periodo", inc), ("fixa_todo_periodo", inc[inc.estrutura == "fixa"])] + \
        [(f"{es}_{est}", inc[(inc.estacao == est) & ((inc.estrutura == "fixa") if es == "fixa" else True)]) for es in ["todas", "fixa"] for est in ["verao", "outono", "inverno", "primavera"]]:
    r_, lo, hi, n_, nd = ic_blocos(s_)
    reg("bootstrap_blocos_7d", f"{nome}_razao", r_, n_, "Razao de somas"); reg("bootstrap_blocos_7d", f"{nome}_ic95_inf", lo, nd, "IC 95% por bootstrap em blocos de 7 dias consecutivos")
    reg("bootstrap_blocos_7d", f"{nome}_ic95_sup", hi, nd, "IC 95% por bootstrap em blocos de 7 dias consecutivos")

# 9.4 Razao por canal e por estacao
ce = inc.groupby(["id_equipamento", "estacao"]).agg(medida=("energia_medida_wh", "sum"), esperada=("energia_esperada_wh", "sum"), n_canal_horas=("energia_medida_wh", "size")).reset_index()
ce["razao_somas"] = ce.medida / ce.esperada
spark.createDataFrame(ce).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_canal_estacao")

# 9.5 Clipping nas horas com POA >= 800 Wh/m2 e histograma das leituras altas
cl2 = spark.sql(f"""WITH h AS (SELECT id_equipamento, hora_local FROM {GOLD}.fato_energia_canal_hora WHERE incluir_aderencia AND poa_wh_m2 >= 800)
    SELECT e.estrutura, count(*) n, count_if(p.potencia_w >= 250) ge250, count_if(p.potencia_w >= 265) ge265, max(p.potencia_w) mx
    FROM {GOLD}.fato_potencia_5min p JOIN h ON p.id_equipamento = h.id_equipamento AND date_trunc('hour', p.instante_coleta_local) = h.hora_local
    JOIN {GOLD}.dim_equipamento e ON e.id_equipamento = p.id_equipamento GROUP BY 1""").toPandas()
for _, r_ in cl2.iterrows():
    reg("clipping", f"{r_.estrutura}_horas_poa800_frac_ge250", r_.ge250 / r_.n, r_.n, "Fracao das leituras de 5 min >= 250 W nas horas incluidas com POA >= 800 Wh/m2")
    reg("clipping", f"{r_.estrutura}_horas_poa800_frac_ge265", r_.ge265 / r_.n, r_.n, "Fracao das leituras de 5 min >= 265 W nas mesmas horas")
    reg("clipping", f"{r_.estrutura}_horas_poa800_max_w", r_.mx, r_.n, "Maior leitura nessas horas (W)")
hist = spark.sql(f"""SELECT cast(floor(potencia_w / 5) * 5 AS INT) faixa, count(*) n FROM {GOLD}.fato_potencia_5min p
    JOIN {GOLD}.dim_equipamento e USING (id_equipamento) WHERE e.estrutura = 'fixa' AND potencia_w >= 230 GROUP BY 1 ORDER BY 1""").toPandas()
for _, r_ in hist.iterrows():
    reg("clipping", f"fixos_histograma_{int(r_.faixa)}w", r_.n, r_.n, "Leituras dos canais fixos na faixa de 5 W que comeca neste valor")

# 9.6 Temperatura de celula com vento e cenarios do orcamento de perdas
gpoa, ta_, ws_ = inc.poa_wh_m2.values, inc.temperatura_ar_c.values, inc.vento_2m_m_s.values
gam = inc.id_equipamento.map(de2.coef_temp_potencia_pct_c).values
fat0 = 1 + gam * (inc.temperatura_celula_noct_c.values - 25) / 100
modelos = {"faiman": np.asarray(pvlib.temperature.faiman(gpoa, ta_, ws_), float),
           "sapm_rack_aberto": np.asarray(pvlib.temperature.sapm_cell(gpoa, ta_, ws_, **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_polymer"]), float)}
med_, e0_ = inc.energia_medida_wh.values, inc.energia_esperada_wh.values
ver_, inv_ = (inc.estacao == "verao").values, (inc.estacao == "inverno").values
for k_, tc_ in modelos.items():
    e_ = e0_ * (1 + gam * (tc_ - 25) / 100) / fat0
    reg("temperatura", f"{k_}_tc_media_c", tc_.mean(), len(inc), "Temperatura de celula media nas canal-horas incluidas (vento a 2 m do NASA POWER)")
    reg("temperatura", f"{k_}_razao", med_.sum() / e_.sum(), len(inc), "Razao de somas com esta temperatura de celula")
    reg("temperatura", f"{k_}_razao_verao", med_[ver_].sum() / e_[ver_].sum(), ver_.sum(), "Razao no verao")
    reg("temperatura", f"{k_}_razao_inverno", med_[inv_].sum() / e_[inv_].sum(), inv_.sum(), "Razao no inverno")
fT = (1 + gam * (modelos["faiman"] - 25) / 100) / fat0
rast_ = (inc.estrutura == "rastreador").values
e275 = e0_.copy()
ri = inc[rast_]; tc275 = ri.temperatura_ar_c.values + (45 - 20) / 800 * ri.poa_wh_m2.values
e275[rast_] = ri.poa_wh_m2.values * 1.624 * 0.169 * 0.95 * (1 - 0.40 * (tc275 - 25) / 100)
cen = {"potencia_cc": e0_ / 0.95, "temperatura_faiman": e0_ * fT, "rastreador_modulos_275wp": e275,
       "cc_mais_faiman": e0_ / 0.95 * fT, "cc_mais_faiman_mais_rastreador_275wp": e275 / 0.95 * fT}
for k_, e_ in cen.items():
    reg("orcamento_perdas", f"{k_}_razao", med_.sum() / e_.sum(), len(inc), "Razao de somas no cenario (CC: sem a eficiencia do microinversor; 275 Wp: modulo TP660P-275 no rastreador)")
    reg("orcamento_perdas", f"{k_}_razao_rastreador", med_[rast_].sum() / e_[rast_].sum(), rast_.sum(), "Razao dos canais do rastreador no cenario")
etol = e0_ * np.where(rast_, (245 + 5) / 245, 1.03)
reg("orcamento_perdas", "tolerancia_limite_superior_razao", med_.sum() / etol.sum(), len(inc),
    "Razao com a potencia real no limite superior da tolerancia (fixos +3%, rastreador +5 W sobre 245 Wp)")
sem_corte = ch[ch.hora_completa & ~ch.canal_sem_geracao_no_dia & ~ch.rastreador_fora_de_operacao_normal & (ch.poa_wh_m2 > 0)]
reg("orcamento_perdas", "sem_corte_50whm2_razao", sem_corte.energia_medida_wh.sum() / sem_corte.energia_esperada_wh.sum(), len(sem_corte),
    "Razao com todas as horas completas com POA > 0 (sem o corte de 50 Wh/m2)")

# 9.7 Limite fisico: razao mensal com a irradiacao do INMET em mai-ago/2021
um = spark.table(f"{GOLD}.gold_incidencia_usina_mes").toPandas()
for _, r_ in um[(um.ano == 2021) & um.mes.between(5, 8)].iterrows():
    reg("limite_fisico_inmet", f"razao_inmet_2021_{int(r_.mes):02d}", r_.energia_medida_horas_inmet_kwh / r_.esperada_inmet_kwh, r_.canal_horas_incluidas,
        "Razao mensal com a energia esperada calculada com a irradiacao do INMET")

# 9.8 Geometria dos modulos fixos e decomposicao de Erbs (pvlib, Perez, temperatura NOCT)
U2 = spark.table(f"{GOLD}.dim_usina").toPandas().iloc[0]
ih = spark.table(f"{GOLD}.fato_irradiancia_hora").select("hora_utc", "hora_local", "ghi_wh_m2", "dni_wh_m2", "dhi_wh_m2").toPandas()
ih["hora_utc"] = pd.to_datetime(ih.hora_utc, utc=True); ih["hora_local"] = pd.to_datetime(ih.hora_local); ih = ih.sort_values("hora_utc")
tm = pd.DatetimeIndex(ih.hora_utc + pd.Timedelta("30min"))
spos = pvlib.solarposition.get_solarposition(tm, U2.latitude, U2.longitude, altitude=U2.altitude_m)
dxt = pvlib.irradiance.get_extra_radiation(tm).values
am_ = pvlib.atmosphere.get_relative_airmass(spos.apparent_zenith.values)
def poa_fixa(tilt, az, dni, dhi):
    r_ = pvlib.irradiance.get_total_irradiance(tilt, az, spos.apparent_zenith.values, spos.azimuth.values, dni, ih.ghi_wh_m2.values, dhi,
                                               dni_extra=dxt, airmass=am_, albedo=0.25, model="perez")
    return pd.Series(np.nan_to_num(np.asarray(r_["poa_global"], float)), index=ih.hora_local.values)
fx2 = inc[inc.estrutura == "fixa"]
def avalia(poa_s):
    m_ = fx2.merge(poa_s.rename("poa_n"), left_on="hora_local", right_index=True)
    p_ = m_.id_equipamento.map
    tc_ = m_.temperatura_ar_c + (p_(de2.noct_c) - 20) / 800 * m_.poa_n
    e_ = m_.poa_n * p_(de2.area_modulo_m2) * p_(de2.eficiencia_modulo) * p_(de2.eficiencia_pcu) * (1 + p_(de2.coef_temp_potencia_pct_c) * (tc_ - 25) / 100)
    h_ = m_.hora_local.dt.hour; es_ = m_.hora_local.dt.month.map(EST); mm = m_.energia_medida_wh
    q = lambda k: mm[k].sum() / e_[k].sum()
    return {"razao": q(slice(None)), "razao_manha_ate_10h": q(h_ <= 9), "razao_tarde_desde_14h": q(h_ >= 14),
            "razao_verao": q(es_ == "verao"), "razao_inverno": q(es_ == "inverno"), "rmse_wh": float(np.sqrt(((mm - e_) ** 2).mean())), "n": len(m_)}
geo = []
for tilt in [10, 15, 20, 25]:
    for az, naz in [(0, "norte"), (345, "15 graus a oeste"), (330, "30 graus a oeste"), (15, "15 graus a leste"), (30, "30 graus a leste")]:
        geo.append({"variante": "perez_dni_dhi_nasa", "inclinacao_graus": tilt, "azimute_graus": az, "orientacao": naz,
                    **avalia(poa_fixa(tilt, az, ih.dni_wh_m2.values, ih.dhi_wh_m2.values))})
# azimute estimado em imagens de satelite (fileira dos fixos girada 7 a 11 graus; modulos voltados para o norte)
for az, naz in [(355, "5 graus a oeste"), (350, "10 graus a oeste")]:
    geo.append({"variante": "perez_dni_dhi_nasa", "inclinacao_graus": 15, "azimute_graus": az, "orientacao": naz,
                **avalia(poa_fixa(15, az, ih.dni_wh_m2.values, ih.dhi_wh_m2.values))})
eb = pvlib.irradiance.erbs(ih.ghi_wh_m2.values, spos.zenith.values, tm.dayofyear)
az_p = float(U2.azimute_modulos_graus)
geo.append({"variante": "perez_erbs_sobre_ghi_nasa", "inclinacao_graus": 15, "azimute_graus": az_p, "orientacao": "modelo principal",
            **avalia(poa_fixa(15, az_p, np.nan_to_num(np.asarray(eb["dni"], float)), np.nan_to_num(np.asarray(eb["dhi"], float))))})
geo = pd.DataFrame(geo)
spark.createDataFrame(geo).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_geometria")
display(geo.round(3))
saida["geometria"] = geo.round(4).to_dict("records")

# 9.9 Rotacao maxima do rastreador: forma do perfil horario rastreador/fixos nos dias classificados como rastreando
# (perfis normalizados pelas 11h-12h, para separar a forma do nivel absoluto)
dias_r = er2[(er2.estado == "rastreando") & ~er2.estado_inferido].data
hr_ = hc2[hc2.hora_local.dt.normalize().isin(dias_r)]
obs_f = hr_[hr_.estrutura == "fixa"].groupby("hora_local").ewp.mean()
obs_t = hr_[hr_.id_equipamento == "403000261021-A"].set_index("hora_local").ewp
ob = pd.concat([obs_t.rename("t"), obs_f.rename("f")], axis=1, sort=True).dropna()
ob["h"] = ob.index.hour
perfil_obs = ob.groupby("h").t.sum() / ob.groupby("h").f.sum()
pf_ = poa_fixa(U2.inclinacao_modulos_graus, U2.azimute_modulos_graus, ih.dni_wh_m2.values, ih.dhi_wh_m2.values)
hs_ = list(range(7, 17))
norm = lambda p: p / p.loc[[11, 12]].mean()
pts = {}
for ma in [15, 30, 45, 60, 90]:
    tr_ = pvlib.tracking.singleaxis(spos.apparent_zenith.values, spos.azimuth.values, axis_tilt=U2.rastreador_inclinacao_eixo_graus,
                                    axis_azimuth=U2.rastreador_azimute_eixo_graus, max_angle=ma, backtrack=False)
    st_ = np.nan_to_num(np.asarray(tr_["surface_tilt"], float), nan=U2.inclinacao_modulos_graus)
    sa_ = np.nan_to_num(np.asarray(tr_["surface_azimuth"], float), nan=U2.azimute_modulos_graus)
    rr_ = pvlib.irradiance.get_total_irradiance(st_, sa_, spos.apparent_zenith.values, spos.azimuth.values, ih.dni_wh_m2.values,
                                                ih.ghi_wh_m2.values, ih.dhi_wh_m2.values, dni_extra=dxt, airmass=am_, albedo=0.25, model="perez")
    pt_ = pd.Series(np.nan_to_num(np.asarray(rr_["poa_global"], float)), index=ih.hora_local.values)
    mm_ = pd.DataFrame({"t": pt_, "f": pf_}).reindex(ob.index)
    perfil_mod = mm_.groupby(ob.h).t.sum() / mm_.groupby(ob.h).f.sum()
    d_ = (norm(perfil_mod) - norm(perfil_obs)).loc[hs_]
    reg("rastreador", f"rotacao_maxima_{ma}_rmse_perfil", float(np.sqrt((d_ ** 2).mean())), len(dias_r),
        "RMSE entre os perfis horarios (7h-16h) rastreador/fixos modelado e observado, normalizados pelas 11h-12h, dias rastreando")
    pts[ma] = pt_
fr_ = (pts[30] / pts[45]).replace([np.inf, -np.inf], np.nan)
mr_ = (inc.estrutura == "rastreador") & (inc.geometria == "rastreamento")
f30 = inc.loc[mr_, "hora_local"].map(fr_).fillna(1).values
e30 = e0_.copy(); e30[mr_.values] = e30[mr_.values] * f30
reg("orcamento_perdas", "rastreador_rotacao_maxima_30_razao", med_.sum() / e30.sum(), len(inc),
    "Razao de somas com rotacao maxima de 30 graus nos dias rastreando (esperada reescalada pela POA; temperatura mantida)")
reg("orcamento_perdas", "rastreador_rotacao_maxima_30_razao_rastreando", med_[mr_.values].sum() / e30[mr_.values].sum(), int(mr_.sum()),
    "Razao dos canais do rastreador nos dias rastreando, com rotacao maxima de 30 graus")

# 10) Conferencia com a documentacao do comissionamento (Matos, 2021, relatorios do Ifes)
# 10.1 Versao do microinversor: frequencia e tensao de rede registradas
SILVER = "fotovoltaica_ifes.silver"
fq = spark.sql(f"""SELECT count(*) n, min(frequencia_hz) fmin, max(frequencia_hz) fmax, percentile_approx(tensao_v, 0.5) v50,
    min(tensao_v) vmin, max(tensao_v) vmax FROM {SILVER}.usina_geracao WHERE potencia_w > 0""").toPandas().iloc[0]
for k_, d_ in [("fmin", "Menor frequencia de rede registrada com potencia > 0 (Hz)"), ("fmax", "Maior frequencia de rede registrada com potencia > 0 (Hz)"),
               ("v50", "Mediana da tensao de rede com potencia > 0 (V)"), ("vmin", "Menor tensao de rede com potencia > 0 (V)"), ("vmax", "Maior tensao de rede com potencia > 0 (V)")]:
    reg("comissionamento", f"rede_{k_}", fq[k_], fq.n, d_)

# 10.2 Soma dos dois canais de cada microinversor contra a saida continua de 500 W
sab = spark.sql(f"""WITH s AS (SELECT id_microinversor, instante_coleta_local t, sum(potencia_w) tot FROM {SILVER}.usina_geracao
    WHERE id_microinversor IN ('403000261629', '403000261021') AND potencia_w IS NOT NULL
    GROUP BY 1, 2 HAVING count(*) = 2 AND min(potencia_w) > 0)
    SELECT id_microinversor, count(*) n, count_if(tot > 500) n500, max(tot) mx, count(DISTINCT CASE WHEN tot > 500 THEN to_date(t) END) dias
    FROM s GROUP BY 1""").toPandas()
for _, r_ in sab.iterrows():
    reg("comissionamento", f"soma_ab_{r_.id_microinversor}_leituras_acima_500w", r_.n500, r_.n, "Leituras com os dois canais gerando em que A + B passa de 500 W")
    reg("comissionamento", f"soma_ab_{r_.id_microinversor}_dias_acima_500w", r_.dias, r_.n, "Dias com ao menos uma leitura A + B acima de 500 W")
    reg("comissionamento", f"soma_ab_{r_.id_microinversor}_maximo_w", r_.mx, r_.n, "Maior soma A + B (W)")

# 10.3 Inicio da geracao do canal B do rastreador (montagem concluida em 02/03/2021 segundo o relatorio)
ib = spark.sql(f"""SELECT min(instante_coleta_local) t FROM {SILVER}.usina_geracao
    WHERE id_microinversor = '403000261021' AND canal = 'B' AND potencia_w > 0""").toPandas().t.iloc[0]
reg("comissionamento", "rastreador_canal_b_primeira_geracao_aaaammdd", int(pd.Timestamp(ib).strftime("%Y%m%d")), 1,
    "Data da primeira leitura com potencia > 0 no canal B do microinversor do rastreador (AAAAMMDD)")

# 10.4 Energia diaria contra o relatorio de iniciacao cientifica (05/03/2021 e 25/05/2021)
ed = spark.sql(f"""SELECT date_format(to_date(instante_coleta_local), 'yyyyMMdd') d, id_microinversor, sum(potencia_w) / 12 / 1000 kwh, count(*) n
    FROM {SILVER}.usina_geracao WHERE to_date(instante_coleta_local) IN ('2021-03-05', '2021-05-25')
    AND id_microinversor IN ('403000261021', '403000261629') GROUP BY 1, 2""").toPandas()
for _, r_ in ed.iterrows():
    reg("comissionamento", f"energia_dia_{r_.d}_{r_.id_microinversor}_kwh", r_.kwh, r_.n,
        "Soma das leituras de 5 min / 12 (kWh), silver; o relatorio informa 4,3 e 3,5 kWh (05/03) e 1,03 e 1,17 kWh (25/05) para rastreador e fixos")

# 10.5 Rastreador / media dos fixos por Wp perto do meio-dia (11h-13h), antes e depois do comissionamento
rp = spark.sql(f"""WITH c AS (SELECT f.hora_local, date(f.hora_local) data, hour(f.hora_local) h, f.id_equipamento, e.estrutura,
        f.energia_medida_wh / e.potencia_nominal_modulo_wp ewp
      FROM {GOLD}.fato_energia_canal_hora f JOIN {GOLD}.dim_equipamento e USING (id_equipamento)
      WHERE f.hora_completa AND NOT f.canal_sem_geracao_no_dia),
    r AS (SELECT hora_local, data, h, id_equipamento, ewp FROM c WHERE id_equipamento LIKE '403000261021-%'),
    x AS (SELECT hora_local, avg(ewp) ewp_fixos, count(*) n_fixos FROM c WHERE estrutura = 'fixa' GROUP BY 1)
    SELECT r.id_equipamento, e.estado, CASE WHEN r.data < '2021-03-03' THEN 'antes' ELSE 'depois' END periodo,
      sum(r.ewp) / sum(x.ewp_fixos) razao, count(*) n
    FROM r JOIN x USING (hora_local) JOIN {GOLD}.estado_rastreador_dia e USING (data)
    WHERE x.n_fixos >= 3 AND r.h BETWEEN 11 AND 12 AND e.estado IN ('parado_referencia', 'rastreando') GROUP BY 1, 2, 3""").toPandas()
for _, r_ in rp.iterrows():
    reg("comissionamento", f"meio_dia_{r_.id_equipamento}_{r_.estado}_{r_.periodo}_razao_por_wp", r_.razao, r_.n,
        "Energia por Wp do canal do rastreador / media dos fixos, 11h-13h, por estado (inclusive herdado) e periodo (antes ou depois de 03/03/2021)")

# 10.6 Orcamento revisado: 275 Wp so no canal A do rastreador antes do comissionamento
pre_ = ((inc.id_equipamento == "403000261021-A") & (inc.hora_local < "2021-03-03")).values
e275p = e0_.copy(); e275p[pre_] = e275[pre_]
for k_, e_ in {"rastreador_275wp_canal_a_antes_comissionamento": e275p,
               "cc_mais_faiman_mais_275wp_antes_comissionamento": e275p / 0.95 * fT}.items():
    reg("orcamento_perdas", f"{k_}_razao", med_.sum() / e_.sum(), len(inc),
        "Razao de somas com o modulo de 275 Wp apenas no canal A do rastreador antes de 03/03/2021 (periodo de montagem)")
reg("orcamento_perdas", "sem_rastreador_antes_comissionamento_razao", med_[~pre_].sum() / e0_[~pre_].sum(), int((~pre_).sum()),
    "Razao de somas sem as horas do canal A do rastreador antes de 03/03/2021")
reg("orcamento_perdas", "canal_a_antes_comissionamento_canal_horas", pre_.sum(), len(inc), "Canal-horas incluidas do canal A do rastreador antes de 03/03/2021")
ecf = e0_ / 0.95 * fT
reg("orcamento_perdas", "cc_mais_faiman_sem_canal_a_antes_comissionamento_razao", med_[~pre_].sum() / ecf[~pre_].sum(), int((~pre_).sum()),
    "Razao de somas com potencia CC e temperatura de Faiman, sem as horas do canal A do rastreador antes de 03/03/2021")
reg("orcamento_perdas", "cc_mais_faiman_mais_tolerancia_sem_canal_a_antes_comissionamento_razao", med_[~pre_].sum() / (ecf * np.where(rast_, (245 + 5) / 245, 1.03))[~pre_].sum(), int((~pre_).sum()),
    "Idem, com a potencia real no limite superior da tolerancia")
ib2 = spark.sql(f"""SELECT min(instante_coleta_local) t FROM {SILVER}.usina_geracao
    WHERE id_microinversor = '403000261629' AND canal = 'B' AND potencia_w > 0""").toPandas().t.iloc[0]
reg("comissionamento", "fixo_403000261629_canal_b_primeira_geracao_aaaammdd", int(pd.Timestamp(ib2).strftime("%Y%m%d")), 1,
    "Data da primeira leitura com potencia > 0 no canal B do microinversor fixo 403000261629 (AAAAMMDD)")

# 10.7 Centroide de ceu claro no plano dos modulos fixos, nos mesmos dias claros da secao 4, por azimute
loc3 = pvlib.location.Location(U2.latitude, U2.longitude, "Etc/GMT+3", U2.altitude_m)
cm = {0: [], 350: [], 330: []}
dias_claros_c = spark.table(f"{GOLD}.avaliacao_centroide_dias_claros").toPandas().data
for d in pd.to_datetime(dias_claros_c):
    tt = pd.date_range(d, periods=1440, freq="min", tz="Etc/GMT+3")
    sp = loc3.get_solarposition(tt); cs = loc3.get_clearsky(tt, model="ineichen", solar_position=sp)
    m0 = sp.apparent_elevation.idxmax(); h0 = m0.hour + m0.minute / 60
    hh = np.asarray(tt.hour + tt.minute / 60, float)
    for az in cm:
        pp = pvlib.irradiance.get_total_irradiance(15, az, sp.apparent_zenith, sp.azimuth, cs.dni, cs.ghi, cs.dhi,
                                                   dni_extra=pvlib.irradiance.get_extra_radiation(tt), model="perez").poa_global.fillna(0).clip(lower=0).values
        cm[az].append(((hh * pp).sum() / pp.sum() - h0) * 60)
for az, nome in [(0, "norte"), (350, "10_graus_oeste"), (330, "30_graus_oeste")]:
    reg("centroide_ceu_claro", f"poa_15_graus_{nome}_centroide_menos_meio_dia_min", float(np.median(cm[az])), len(cm[az]),
        "Mediana, nos dias claros da secao 4, do centroide da irradiancia de ceu claro (Ineichen, Perez) no plano dos fixos menos o meio-dia solar (min)")

# 10.8 Leituras acima da potencia nominal nos canais do rastreador, antes e depois do comissionamento
an = spark.sql(f"""SELECT id_equipamento, CASE WHEN instante_coleta_local < '2021-03-03' THEN 'antes' ELSE 'depois' END periodo, count(*) n
    FROM {GOLD}.fato_potencia_5min WHERE id_equipamento LIKE '403000261021-%' AND flag_potencia_acima_nominal GROUP BY 1, 2""").toPandas()
for _, r_ in an.iterrows():
    reg("comissionamento", f"acima_nominal_{r_.id_equipamento}_{r_.periodo}", r_.n, r_.n,
        "Leituras com flag_potencia_acima_nominal no canal do rastreador, antes ou depois de 03/03/2021")
reg("orcamento_perdas", "cc_mais_faiman_mais_tolerancia_razao", med_.sum() / (ecf * np.where(rast_, (245 + 5) / 245, 1.03)).sum(), len(inc),
    "Razao de somas com potencia CC, temperatura de Faiman e tolerancia no limite superior, todas as horas incluidas")

# 10.9 Razao com a irradiacao do INMET e com o NASA POWER fora do periodo anomalo da estacao (mesmas canal-horas)
fi = spark.sql(f"""SELECT sum(energia_medida_wh) / sum(energia_esperada_wh) nasa, sum(energia_medida_wh) / sum(esperada_inmet_noct_wh) inmet, count(*) n
    FROM {GOLD}.fato_energia_canal_hora WHERE incluir_aderencia AND esperada_inmet_noct_wh IS NOT NULL
    AND NOT (year(hora_local) = 2021 AND month(hora_local) BETWEEN 5 AND 8)""").toPandas().iloc[0]
reg("validacao_inmet", "razao_inmet_sem_mai_ago_2021", fi.inmet, fi.n, "Razao de somas com a energia esperada calculada com a irradiacao do INMET, fora de mai-ago/2021")
reg("validacao_inmet", "razao_nasa_mesmas_horas_sem_mai_ago_2021", fi.nasa, fi.n, "Razao de somas com o NASA POWER nas mesmas canal-horas")
# 10.10 Razao por canal no periodo e energia esperada com o Atlas no agregado
pc = inc.groupby("id_equipamento").agg(m=("energia_medida_wh", "sum"), e=("energia_esperada_wh", "sum"), n=("energia_medida_wh", "size"))
for c_, r_ in pc.iterrows():
    reg("canais", f"razao_{c_}", r_.m / r_.e, r_.n, "Razao de somas por canal, canal-horas incluidas")
at = spark.table(f"{GOLD}.energia_esperada_atlas_mes").toPandas()
reg("atlas", "razao_agregada", (at.dias_com_canal_completo * at.energia_medida_kwh_dia).sum() / (at.dias_com_canal_completo * at.energia_esperada_atlas_kwh_dia).sum(),
    int(at.dias_com_canal_completo.sum()), "Razao entre energia medida e esperada com a climatologia do Atlas, ponderada pelos dias com todos os canais completos")

# 11) Correlacao: sensibilidade a erros de nivel e de forma (Secoes 2.3 e 4.3.3)
# Mesmas horas pareadas da base horaria (secao 2): energia da usina = soma das canal-horas incluidas
hp = ch[ch.incluir_aderencia & ch.hora_local.isin(par.hora_local)].copy()
hp["m_a"] = np.where(hp.id_equipamento.str.endswith("-A"), hp.energia_medida_wh, 0.0)
hp["e_ghi"] = hp.energia_esperada_wh * hp.ghi_wh_m2 / hp.poa_wh_m2.where(hp.poa_wh_m2 > 0)
ag = hp.groupby("hora_local")[["energia_medida_wh", "m_a", "energia_esperada_wh", "e_ghi"]].sum()
assert len(ag) == met[0]["n"] and abs(np.corrcoef(ag.energia_medida_wh, ag.energia_esperada_wh)[0, 1] - met[0]["correlacao"]) < 1e-9
for nome, cm, ce, desc in [("modelo_principal", "energia_medida_wh", "energia_esperada_wh", "modelo principal"),
                           ("so_canal_a_medido", "m_a", "energia_esperada_wh", "energia medida so do canal A; esperada de todos os modulos"),
                           ("ghi_no_lugar_da_poa", "energia_medida_wh", "e_ghi", "esperada reescalada por GHI/POA (temperatura de celula mantida)"),
                           ("esperada_vezes_0_95", "energia_medida_wh", None, "esperada multiplicada por 0,95 (erro de escala, como a premissa CC x CA)")]:
    e_ = ag.energia_esperada_wh * 0.95 if ce is None else ag[ce]
    reg("correlacao_sensibilidade", f"r_horas_pareadas_{nome}", np.corrcoef(ag[cm], e_)[0, 1], len(ag),
        f"Correlacao horaria entre energia medida e esperada da usina nas horas pareadas: {desc}")
    reg("correlacao_sensibilidade", f"razao_horas_pareadas_{nome}", ag[cm].sum() / e_.sum(), len(ag), f"Razao de somas nas mesmas horas: {desc}")
# canais do rastreador (mesmos recortes da secao 8.4)
for nome, msk in [("rastreador_principal", ia & rast), ("rastreador_sem_excluir_travado", sem_trat & rast)]:
    reg("correlacao_sensibilidade", f"r_canal_hora_{nome}", np.corrcoef(hc.energia_medida_wh[msk], hc.energia_esperada_wh[msk])[0, 1], int(msk.sum()),
        "Correlacao por canal-hora nos canais do rastreador (mesmo recorte da razao da secao 8.4)")
# alinhamento: correlacao e razoes de manha e tarde entre 0 e -15 minutos (tabela avaliacao_alinhamento)
for k in [0, -5, -10, -15]:
    a_ = ali[ali.deslocamento_min == k].iloc[0]
    reg("correlacao_sensibilidade", f"r_alinhamento_{abs(k)}min", a_.correlacao, a_.n, f"Correlacao por canal-hora dos modulos fixos com deslocamento de {k} min (secao 5)")
# decomposicao de Murphy (1988): RMSE^2 = MBE^2 + (s_m - s_e)^2 + 2 s_m s_e (1 - r), desvios-padrao com divisor n
for nome, cm in [("modelo_principal", "energia_medida_wh"), ("so_canal_a_medido", "m_a")]:
    m_, e_ = ag[cm].values, ag.energia_esperada_wh.values
    r_ = np.corrcoef(m_, e_)[0, 1]; sm_, se_ = m_.std(), e_.std(); mse_ = ((m_ - e_) ** 2).mean()
    partes = {"vies": (m_ - e_).mean() ** 2, "dispersao": (sm_ - se_) ** 2, "correlacao": 2 * sm_ * se_ * (1 - r_)}
    assert abs(sum(partes.values()) - mse_) / mse_ < 1e-9
    for parte, v_ in partes.items():
        reg("decomposicao_murphy", f"horas_pareadas_{nome}_fracao_{parte}", v_ / mse_, len(ag), "Fracao do quadrado do RMSE horario (horas pareadas) na parcela indicada")
# base mensal: correlacao dominada pela cobertura (numero de canal-horas incluidas no mes)
reg("correlacao_sensibilidade", "r_mensal", np.corrcoef(mm.energia_medida_kwh, mm.energia_esperada_kwh)[0, 1], len(mm), "Correlacao mensal (Tabela de erros)")
reg("correlacao_sensibilidade", "r_mensal_esperada_x_canal_horas", np.corrcoef(mm.energia_esperada_kwh, mm.canal_horas_incluidas)[0, 1], len(mm),
    "Correlacao entre a energia esperada mensal e o numero de canal-horas incluidas no mes")
reg("correlacao_sensibilidade", "r_mensal_por_canal_hora", np.corrcoef(mm.energia_medida_kwh / mm.canal_horas_incluidas, mm.energia_esperada_kwh / mm.canal_horas_incluidas)[0, 1],
    len(mm), "Correlacao mensal com as energias divididas pelas canal-horas incluidas")
reg("correlacao_sensibilidade", "canal_horas_mes_min", mm.canal_horas_incluidas.min(), len(mm), "Menor numero de canal-horas incluidas num mes da base mensal")
reg("correlacao_sensibilidade", "canal_horas_mes_max", mm.canal_horas_incluidas.max(), len(mm), "Maior numero de canal-horas incluidas num mes da base mensal")

ver = pd.DataFrame(V)
spark.createDataFrame(ver).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.avaliacao_verificacoes")
display(ver)
saida["verificacoes"] = ver.round(4).to_dict("records")

# COMMAND ----------

dbutils.notebook.exit(json.dumps(saida, default=str, ensure_ascii=False))
