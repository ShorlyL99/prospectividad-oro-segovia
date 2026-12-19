"""Modelo de prospectividad de oro filoniano: se entrena en Antioquia y el informe se enfoca en Segovia-Remedios.

    python modelo.py

Lee datos/ (de descargar.py) y deja en salidas/:
  prospectividad.tif   puntaje 0-1 del modelo final en la malla de 200 m
  clases.tif           1 baja, 2 media (15-35 % del área con mayor puntaje), 3 alta (5-15 %), 4 muy alta (5 %)
  validacion.json      AUC y curva de predicción por bloques espaciales, y chequeo con títulos ANM
  importancia.csv      importancia por permutación de cada variable (fuera de muestra)
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DATOS, SALIDAS = BASE / "datos", BASE / "salidas"
BLOQUE_KM = 20
CORTES = {4: 0.05, 3: 0.15, 2: 0.35}  # fracción del área con mayor puntaje que cae en cada clase o más alta
GRUPOS = {"Q": "cuaternario", "S": "sedimentaria", "P": "plutonica", "M": "metamorfica", "V": "volcanica"}
SEMILLA = 0


def grupo(simbolo):
    """Grupo de roca a partir del símbolo del SGC: 'J-Pi' → plutónica, 'Q-al' → cuaternario."""
    s = str(simbolo).strip()
    return "cuaternario" if s.startswith("Q") else GRUPOS.get(s.split("-")[-1][:1], "otra")


def rumbo(linea):
    """Rumbo (0-180°) de la recta entre los extremos de una línea."""
    (x0, y0), (x1, y1) = linea.coords[0], linea.coords[-1]
    return np.degrees(np.arctan2(x1 - x0, y1 - y0)) % 180


def distancia_km(mascara, res):
    return ndimage.distance_transform_edt(~mascara) * res / 1000


def variables(perfil, valido):
    forma, t, res = (perfil["height"], perfil["width"]), perfil["transform"], perfil["transform"].a
    capas = {}
    with rasterio.open(DATOS / "dem.tif") as s:
        z = s.read(1, masked=True).filled(np.nan)
    relleno = np.where(np.isnan(z), np.nanmean(z), z)
    dy, dx = np.gradient(relleno, res)
    capas["elevacion"] = z
    capas["pendiente"] = np.degrees(np.arctan(np.hypot(dx, dy)))
    ventana = int(1000 / res) | 1  # 1 km
    capas["relieve_1km"] = ndimage.maximum_filter(relleno, ventana) - ndimage.minimum_filter(relleno, ventana)

    geo = gpd.read_file(DATOS / "geologia.geojson").to_crs(perfil["crs"])
    simbolos = sorted(geo.SimboloUC.str.strip().unique())
    codigo = rasterize(zip(geo.geometry, geo.SimboloUC.str.strip().map({s: i + 1 for i, s in enumerate(simbolos)})),
                       forma, transform=t, fill=0, dtype="uint16")
    grupos = np.array([""] + [grupo(s) for s in simbolos])[codigo]
    for g in GRUPOS.values():  # el grupo de roca generaliza entre regiones; la unidad aporta el detalle
        capas[f"roca_{g}"] = (grupos == g).astype("float32")
    for i, s in enumerate(simbolos):  # una variable por unidad del mapa que cubra al menos el 1 % del área
        if (codigo[valido] == i + 1).mean() >= 0.01:
            capas[f"unidad_{s}"] = (codigo == i + 1).astype("float32")
    pluton = np.isin(codigo, [i + 1 for i, s in enumerate(simbolos) if grupo(s) == "plutonica"])
    # dentro del intrusivo la distancia al exterior, fuera la distancia al intrusivo: una de las dos es 0
    capas["dist_contacto_intrusivo_km"] = distancia_km(pluton, res) + distancia_km(~pluton, res)

    fallas = gpd.read_file(DATOS / "fallas.geojson").to_crs(perfil["crs"]).explode(index_parts=False)
    fallas = fallas[fallas.length > 0]
    todas = rasterize(((g, 1) for g in fallas.geometry), forma, transform=t, all_touched=True).astype(bool)
    ns = fallas[fallas.geometry.map(rumbo).pipe(lambda r: (r < 30) | (r > 150))]  # sistema N-S de Otú y Nus
    norte_sur = rasterize(((g, 1) for g in ns.geometry), forma, transform=t, all_touched=True).astype(bool)
    capas["dist_fallas_km"] = distancia_km(todas, res)
    capas["dist_fallas_ns_km"] = distancia_km(norte_sur, res)
    capas["densidad_fallas"] = ndimage.uniform_filter(todas.astype("float32"), int(5000 / res) | 1)  # ventana de 5 km
    for k, v in capas.items():  # huecos en los bordes del DEM: mediana del área, para no perder píxeles
        v = v.astype("float32")
        v[~np.isfinite(v)] = np.nanmedian(v[valido])
        capas[k] = v
    return capas


def muestras(depositos, perfil, valido, rng):
    """Píxeles de depósito (con sus 8 vecinos: las coordenadas tienen errores de cientos de metros) y de fondo."""
    forma, t = (perfil["height"], perfil["width"]), perfil["transform"]
    filas, cols = rasterio.transform.rowcol(t, depositos.geometry.x, depositos.geometry.y)
    pos, deposito = [], []
    for i, (f, c) in enumerate(zip(filas, cols)):
        for df in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if 0 <= f + df < forma[0] and 0 <= c + dc < forma[1] and valido[f + df, c + dc]:
                    pos.append((f + df, c + dc))
                    deposito.append(i)
    cerca = np.zeros(forma, bool)
    cerca[tuple(np.array(pos).T)] = True
    lejos = valido & (distancia_km(cerca, t.a) > 1)
    candidatos = np.flatnonzero(lejos)
    fondo = np.unravel_index(rng.choice(candidatos, 10000, replace=False), forma)
    f = np.r_[np.array(pos)[:, 0], fondo[0]]
    c = np.r_[np.array(pos)[:, 1], fondo[1]]
    y = np.r_[np.ones(len(pos)), np.zeros(len(fondo[0]))]
    x_m, y_m = t * (c + 0.5, f + 0.5)
    bloque = (np.floor(x_m / (BLOQUE_KM * 1000)) * 1000 + np.floor(y_m / (BLOQUE_KM * 1000))).astype(int)
    return f, c, y, bloque, np.r_[deposito, -np.ones(len(fondo[0]), int)]


def modelos():
    return {"random_forest": RandomForestClassifier(500, min_samples_leaf=20, max_features="sqrt", class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=SEMILLA),
            "regresion_logistica": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced",
                                                                                        max_iter=2000))}


def percentil_area(mapa, valido, puntajes):
    """Fracción del área válida con puntaje mayor o igual a cada valor: 0,05 = en el 5 % más prospectivo."""
    orden = np.sort(mapa[valido])
    return 1 - np.searchsorted(orden, puntajes, side="left") / len(orden)


def validar(X, y, bloque, deposito, matriz, valido, nombres):
    """Validación cruzada por bloques espaciales: AUC y, para cada depósito no visto, en qué fracción del área cae."""
    resultados = {}
    for nombre, modelo in modelos().items():
        auc, area_dep, imp = [], {}, []
        for k, (ent, pru) in enumerate(GroupKFold(5).split(X, y, bloque)):
            m = modelo.fit(X[ent], y[ent])
            p = m.predict_proba(X[pru])[:, 1]
            auc.append(roc_auc_score(y[pru], p))
            mapa = np.zeros(valido.shape, "float32")
            mapa[valido] = m.predict_proba(matriz)[:, 1]
            for d in np.unique(deposito[pru][deposito[pru] >= 0]):  # el mejor de sus 9 píxeles
                sel = pru[deposito[pru] == d]
                area_dep[int(d)] = float(percentil_area(mapa, valido, m.predict_proba(X[sel])[:, 1]).min())
            if nombre == "random_forest":
                imp.append(permutation_importance(m, X[pru], y[pru], scoring="roc_auc", n_repeats=5,
                                                  random_state=SEMILLA).importances_mean)
        areas = np.array(list(area_dep.values()))
        resultados[nombre] = {
            "auc_media": float(np.mean(auc)), "auc_de": float(np.std(auc)),
            "depositos_validados": len(areas),
            "capturados": {f"{a:.2f}": float((areas <= a).mean()) for a in (0.05, 0.15, 0.35)},
            "curva": [[float(a), float((areas <= a).mean())] for a in np.linspace(0, 1, 101)]}
        if imp:
            resultados[nombre]["importancia"] = dict(zip(nombres, np.mean(imp, axis=0).tolist()))
    return resultados


def clases(mapa, valido):
    area = percentil_area(mapa, valido, mapa[valido])
    v = np.ones(area.shape, "uint8")
    for clase, corte in sorted(CORTES.items()):  # de media a muy alta: cada corte más estricto sobrescribe
        v[area <= corte + 1e-9] = clase  # tolerancia: 1 - 0,95 no da 0,05 exacto en coma flotante
    c = np.zeros(mapa.shape, "uint8")
    c[valido] = v
    return c


def chequeo_titulos(c, perfil):
    """Títulos de oro en explotación (sin platino, que suele indicar aluvión): qué parte de su área cae en cada clase."""
    t = gpd.read_file(DATOS / "titulos.geojson").to_crs(perfil["crs"])
    filon = t[t.ETAPA.str.startswith("Explota") & ~t.MINERALES.str.contains("PLATINO")]
    dentro = rasterize(((g, 1) for g in filon.geometry), c.shape, transform=perfil["transform"]).astype(bool)
    area_total = (c > 0).sum()
    return {"titulos": len(filon),
            "por_clase": {str(k): {"pct_area_titulos": float(((c == k) & dentro).sum() / (dentro & (c > 0)).sum()),
                                   "pct_area_total": float((c == k).sum() / area_total)} for k in (1, 2, 3, 4)}}


def main():
    SALIDAS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEMILLA)
    with rasterio.open(DATOS / "dem.tif") as s:
        perfil, valido = s.profile, s.read(1) != s.nodata
    muni = gpd.read_file(DATOS / "municipios.geojson").to_crs(perfil["crs"])
    valido &= rasterize(((g, 1) for g in muni.geometry), valido.shape, transform=perfil["transform"]).astype(bool)
    capas = variables(perfil, valido)
    nombres = list(capas)
    matriz = np.stack([capas[k][valido] for k in nombres], axis=1)
    dep = gpd.read_file(DATOS / "depositos.geojson").to_crs(perfil["crs"])
    f, c, y, bloque, deposito = muestras(dep, perfil, valido, rng)
    X = np.stack([capas[k][f, c] for k in nombres], axis=1)
    print(f"{len(dep)} depósitos ({int(y.sum())} píxeles) y {int((y == 0).sum())} de fondo, "
          f"{len(np.unique(bloque))} bloques de {BLOQUE_KM} km")

    val = validar(X, y, bloque, deposito, matriz, valido, nombres)
    for k, v in val.items():
        print(f"{k}: AUC {v['auc_media']:.2f} ± {v['auc_de']:.2f}; capturados {v['capturados']}")

    final = modelos()["random_forest"].fit(X, y)
    mapa = np.full(valido.shape, np.nan, "float32")
    mapa[valido] = final.predict_proba(matriz)[:, 1]
    c = clases(np.nan_to_num(mapa), valido)
    val["titulos_anm"] = chequeo_titulos(c, perfil)
    print("títulos ANM:", val["titulos_anm"])

    with rasterio.open(SALIDAS / "prospectividad.tif", "w", **(perfil | {"dtype": "float32", "nodata": np.nan})) as o:
        o.write(mapa, 1)
    with rasterio.open(SALIDAS / "clases.tif", "w", **(perfil | {"dtype": "uint8", "nodata": 0})) as o:
        o.write(c, 1)
    (SALIDAS / "validacion.json").write_text(json.dumps(val, indent=1, ensure_ascii=False), encoding="utf-8")
    imp = pd.Series(val["random_forest"]["importancia"]).sort_values(ascending=False)
    imp.rename("caida_auc").to_csv(SALIDAS / "importancia.csv", index_label="variable")
    print(imp.round(3).to_string())


if __name__ == "__main__":
    main()
