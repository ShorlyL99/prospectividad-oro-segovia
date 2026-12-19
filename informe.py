"""Informe de prospectividad de oro filoniano en el distrito Segovia-Remedios.

    python informe.py

Lee datos/ y salidas/ (de descargar.py y modelo.py) y deja salidas/blancos.geojson, las figuras e informe/index.html.
"""
import base64
import io
import json
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy import ndimage
from shapely.geometry import shape

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).parent
DATOS, SALIDAS, INFORME = BASE / "datos", BASE / "salidas", BASE / "informe"
DISTRITO = ["Segovia", "Remedios"]
MIN_KM2 = 1
COLORES = {2: "#f3d27a", 3: "#ec8a3a", 4: "#b8321f"}
NOMBRES = {1: "Baja", 2: "Media", 3: "Alta", 4: "Muy alta"}
ETIQUETAS = {"dist_contacto_intrusivo_km": "Distancia al contacto intrusivo", "elevacion": "Elevación",
             "densidad_fallas": "Densidad de fallas", "relieve_1km": "Relieve local (1 km)", "pendiente": "Pendiente",
             "dist_fallas_km": "Distancia a fallas", "dist_fallas_ns_km": "Distancia a fallas N-S"}


def n(x, decimales=1):
    """Número a la colombiana: 1.234,5."""
    return f"{x:,.{decimales}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def etiqueta(v):
    if v.startswith("unidad_"):
        return f"Unidad {v[7:]}"
    if v.startswith("roca_"):
        return f"Roca {v[5:].replace('plutonica', 'plutónica').replace('metamorfica', 'metamórfica').replace('volcanica', 'volcánica')}"
    return ETIQUETAS.get(v, v)


def blancos(clases, puntaje, perfil, distrito, titulos, depositos, geologia):
    """Zonas de clase muy alta de al menos MIN_KM2 dentro del distrito, con su contexto."""
    t = perfil["transform"]
    km2 = (t.a / 1000) ** 2
    dentro = rasterize(((g, 1) for g in distrito.geometry), clases.shape, transform=t).astype(bool)
    lab, _ = ndimage.label((clases == 4) & dentro)
    tam = np.bincount(lab.ravel())
    filas = []
    for k in np.flatnonzero(tam >= MIN_KM2 / km2):
        if k == 0:
            continue
        geom = shape(next(g for g, v in shapes(lab.astype("int32"), lab == k, transform=t) if v == k))
        filas.append({"area_km2": tam[k] * km2, "puntaje": float(puntaje[lab == k].mean()), "geometry": geom})
    b = gpd.GeoDataFrame(filas, crs=perfil["crs"]).sort_values("area_km2", ascending=False).reset_index(drop=True)
    b.insert(0, "blanco", [f"B{i + 1:02d}" for i in range(len(b))])
    oro = titulos.union_all()
    b["pct_titulado"] = 100 * b.geometry.intersection(oro).area / b.area
    b["dist_deposito_km"] = [depositos.distance(g).min() / 1000 for g in b.geometry]
    b["municipio"] = gpd.sjoin(b.set_geometry(b.representative_point()), distrito, predicate="within").municipio
    unidad = gpd.overlay(b[["blanco", "geometry"]], geologia[["SimboloUC", "UGIntegrad", "geometry"]], how="intersection")
    unidad = unidad.assign(a=unidad.area).sort_values("a").groupby("blanco").last()
    b["unidad"] = b.blanco.map(unidad.UGIntegrad.str.strip().where(unidad.UGIntegrad.str.strip() != "", unidad.SimboloUC))
    centro = b.representative_point().to_crs(4326)
    b["lat"], b["lon"] = centro.y.round(4), centro.x.round(4)
    return b


def a_wgs84(clases, perfil, limites):
    """Recorte de las clases en lon/lat para superponerlo en el mapa web."""
    ventana = rasterio.windows.from_bounds(*limites, transform=perfil["transform"]).round_offsets().round_lengths()
    sub = clases[ventana.toslices()]
    t_sub = rasterio.windows.transform(ventana, perfil["transform"])
    lim = rasterio.windows.bounds(ventana, perfil["transform"])
    t, w, h = calculate_default_transform(perfil["crs"], 4326, sub.shape[1], sub.shape[0], *lim)
    out = np.zeros((h, w), "uint8")
    reproject(sub, out, src_transform=t_sub, src_crs=perfil["crs"], dst_transform=t, dst_crs=4326,
              resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    rgba = np.zeros((h, w, 4), "uint8")
    for k, col in COLORES.items():
        rgba[out == k] = [int(col[i:i + 2], 16) for i in (1, 3, 5)] + [170]
    oeste, norte = t * (0, 0)
    este, sur = t * (w, h)
    return rgba, [[sur, oeste], [norte, este]]


def mapa(clases, perfil, distrito, titulos, depositos, b):
    limites = distrito.buffer(5000).total_bounds
    m = folium.Map(location=[7.05, -74.75], zoom_start=10, tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri, Maxar, Earthstar Geographics", name="Imagen satelital (Esri)").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri", name="Mapa topográfico (Esri)", show=False).add_to(m)
    rgba, lim = a_wgs84(clases, perfil, limites)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    folium.raster_layers.ImageOverlay("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), lim,
                                      name="Prospectividad (media, alta, muy alta)").add_to(m)
    folium.GeoJson(distrito.to_crs(4326), name="Municipios del distrito", style_function=lambda _: {
        "fill": False, "color": "#fff", "weight": 2}, tooltip=folium.GeoJsonTooltip(["municipio"], aliases=["Municipio"])).add_to(m)
    caja = gpd.GeoSeries.from_xy([limites[0], limites[2]], [limites[1], limites[3]], crs=perfil["crs"]).total_bounds
    cerca = titulos.cx[caja[0]:caja[2], caja[1]:caja[3]]
    folium.GeoJson(cerca.assign(geometry=cerca.simplify(30)).to_crs(4326)[["CODIGO_EXPEDIENTE", "ETAPA", "geometry"]],
                   name="Títulos con oro (ANM)", show=False,
                   style_function=lambda _: {"color": "#f2d14b", "weight": 1, "fillOpacity": 0.05},
                   tooltip=folium.GeoJsonTooltip(["CODIGO_EXPEDIENTE", "ETAPA"], aliases=["Título", "Etapa"])).add_to(m)
    capa = b.to_crs(4326).assign(area=b.area_km2.map(n), titulado=b.pct_titulado.map(lambda v: f"{n(v, 0)} %"),
                                 dist=b.dist_deposito_km.map(n))
    folium.GeoJson(capa[["blanco", "area", "unidad", "titulado", "dist", "geometry"]], name="Blancos de exploración",
                   style_function=lambda _: {"color": "#fff", "weight": 2, "fillOpacity": 0},
                   tooltip=folium.GeoJsonTooltip(["blanco", "area", "unidad", "titulado", "dist"],
                                                 aliases=["Blanco", "Área (km²)", "Unidad", "Área titulada", "Depósito más cercano (km)"])).add_to(m)
    puntos = folium.FeatureGroup(name="Depósitos conocidos").add_to(m)
    dep = depositos.to_crs(4326)
    for r in dep.cx[lim[0][1]:lim[1][1], lim[0][0]:lim[1][0]].itertuples():
        folium.CircleMarker([r.geometry.y, r.geometry.x], radius=4, color="#111", weight=1, fill=True, fill_color="#ffe14d",
                            fill_opacity=1, tooltip=f"{r.nombre} ({r.fuente})").add_to(puntos)
    folium.LayerControl(collapsed=True).add_to(m)
    fig = folium.Figure(height=600)
    m.add_to(fig)
    return fig._repr_html_()


def figuras(val):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for clave, nombre, color in [("random_forest", "Random forest", "#b8321f"), ("regresion_logistica", "Regresión logística", "#6b5f52")]:
        c = np.array(val[clave]["curva"])
        ax.plot(100 * c[:, 0], 100 * c[:, 1], color=color, lw=2, label=f"{nombre} (AUC {n(val[clave]['auc_media'], 2)})")
    ax.plot([0, 100], [0, 100], ls="--", color="#999", lw=1, label="Al azar")
    ax.set(xlabel="% del área de Antioquia, de mayor a menor puntaje", ylabel="% de depósitos no vistos capturados",
           xlim=(0, 100), ylim=(0, 100))
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SALIDAS / "curva_prediccion.png", dpi=150)
    plt.close(fig)

    imp = pd.Series(val["random_forest"]["importancia"]).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh([etiqueta(v) for v in imp.index], imp.values, color="#b8321f")
    ax.set(xlabel="Caída del AUC al permutar la variable\n(fuera de muestra)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(SALIDAS / "importancia.png", dpi=150)
    plt.close(fig)


def img(ruta):
    return "data:image/png;base64," + base64.b64encode(ruta.read_bytes()).decode()


def html(val, b, dist_clases, n_dep_distrito, mapa_html):
    rf = val["random_forest"]
    cap = rf["capturados"]
    tit = val["titulos_anm"]["por_clase"]
    libres = b[(b.pct_titulado < 10)]
    nuevos = libres[libres.dist_deposito_km > 3]
    kpis = [(n(rf["auc_media"], 2), "AUC por bloques espaciales de 20 km", "#6b5f52"),
            (f"{n(100 * cap['0.05'], 0)} %", "de los depósitos no vistos caen en el 5 % del área", "#b8321f"),
            (f"{n(100 * (dist_clases[3] + dist_clases[4]), 0)} %", "del distrito en clase alta o muy alta", "#ec8a3a"),
            (str(len(b)), f"blancos de clase muy alta (≥ {MIN_KM2} km²)", "#f3d27a")]
    resumen = [
        f"El modelo se entrenó con <b>{rf['depositos_validados']} depósitos de oro filoniano de Antioquia</b> y se validó dejando "
        f"fuera bloques de 20 km. El 5 % del área con mayor puntaje captura el <b>{n(100 * cap['0.05'], 0)} %</b> de los depósitos "
        f"que el modelo no vio, y el 35 % del área captura el <b>{n(100 * cap['0.35'], 0)} %</b>.",
        f"Como chequeo independiente, la clase muy alta ocupa el 5 % de Antioquia pero tiene el "
        f"<b>{n(100 * tit['4']['pct_area_titulos'], 1)} %</b> del área de los {val['titulos_anm']['titulos']} títulos de oro en "
        f"explotación: {n(tit['4']['pct_area_titulos'] / tit['4']['pct_area_total'], 1)} veces lo esperado al azar.",
        f"En Segovia y Remedios, el {n(100 * dist_clases[4], 0)} % del área es de clase muy alta y el {n(100 * dist_clases[3], 0)} % "
        f"de clase alta. Hay {n_dep_distrito} depósitos conocidos en el distrito.",
        f"De los {len(b)} blancos de clase muy alta, <b>{len(libres)}</b> tienen menos del 10 % de su área en títulos con oro, "
        f"y <b>{len(nuevos)}</b> de esos están a más de 3 km de un depósito conocido."]
    filas = "".join(
        f"<tr><td>{r.blanco}</td><td>{n(r.area_km2)}</td><td>{r.municipio}</td><td>{r.unidad}</td><td>{n(r.pct_titulado, 0)} %</td>"
        f"<td>{n(r.dist_deposito_km)}</td><td>{r.lat}, {r.lon}</td></tr>" for r in b.head(15).itertuples())
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prospectividad de oro filoniano · Segovia-Remedios</title>
<style>
 body{{font:15px/1.5 system-ui,Segoe UI,sans-serif;color:#2a2219;max-width:980px;margin:0 auto;padding:24px;background:#faf8f4}}
 h1{{font-size:26px;margin:0}} h2{{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #e1d9cc;padding-bottom:4px}}
 .sub{{color:#6b5f52;margin:4px 0 20px}}
 .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
 .kpi{{background:#fff;border:1px solid #e8e1d5;border-left-width:6px;border-radius:8px;padding:12px}}
 .kpi b{{display:block;font-size:24px;font-variant-numeric:tabular-nums}} .kpi span{{color:#6b5f52;font-size:13px}}
 .dos{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
 img{{width:100%}} table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
 td,th{{text-align:left;padding:5px 8px;border-bottom:1px solid #efe9df}} th{{font-size:13px;color:#6b5f52}}
 .leyenda span{{display:inline-block;width:14px;height:14px;border-radius:3px;margin:0 4px -2px 12px}}
 .nota{{color:#6b5f52;font-size:13px}} footer{{margin-top:32px;color:#6b5f52;font-size:12px}}
 @media(max-width:700px){{.kpis,.dos{{grid-template-columns:1fr 1fr}} .dos{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Prospectividad de oro filoniano · Segovia-Remedios</h1>
<p class="sub">Nordeste antioqueño. Modelo de machine learning entrenado con los depósitos de oro filoniano de Antioquia.</p>
<div class="kpis">{"".join(f'<div class="kpi" style="border-left-color:{col}"><b>{v}</b><span>{t}</span></div>' for v, t, col in kpis)}</div>
<h2>Resumen</h2><ul>{"".join(f"<li>{r}</li>" for r in resumen)}</ul>
<h2>Mapa de prospectividad</h2>
<p class="nota leyenda">Clases por área de Antioquia: {"".join(f'<span style="background:{COLORES[k]}"></span>{NOMBRES[k]}' for k in (2, 3, 4))}
(media: 15-35 % del área con mayor puntaje; alta: 5-15 %; muy alta: 5 %). Los blancos van con borde blanco y los depósitos conocidos en amarillo.</p>
{mapa_html}
<h2>Blancos de exploración más grandes</h2>
<table><tr><th>Blanco</th><th>Área (km²)</th><th>Municipio</th><th>Unidad geológica</th><th>Área titulada (oro)</th><th>Depósito conocido más cercano (km; 0 = dentro)</th><th>Lat, lon</th></tr>{filas}</table>
<p class="nota">Un blanco sin título y lejos de depósitos conocidos es un área para verificar en campo, no un hallazgo.
Las zonas con título también pueden tener otras restricciones (áreas protegidas, zonas de reserva, comunidades).</p>
<h2>Validación</h2>
<div class="dos"><img src="{img(SALIDAS / 'curva_prediccion.png')}" alt="Curva de predicción del modelo">
<img src="{img(SALIDAS / 'importancia.png')}" alt="Importancia de las variables"></div>
<h2>Método</h2>
<p class="nota">Ejemplos: {rf['depositos_validados']} minas, depósitos y ocurrencias de oro de Antioquia (Servicio Geológico Colombiano y base MRDS
del USGS), sin aluviones (los que caen en depósitos cuaternarios) ni pórfidos de cobre. Cada depósito toma también sus 8 píxeles vecinos,
porque las coordenadas tienen errores de hasta un kilómetro. El fondo son 10.000 píxeles al azar a más de 1 km de cualquier depósito.
Variables en una malla de 200 m: grupo de roca y unidad del Mapa Geológico de Colombia, distancia al contacto de los intrusivos,
distancia a fallas (todas y las de rumbo norte-sur), densidad de fallas, elevación, pendiente y relieve local (DEM Copernicus GLO-90).
El modelo es un random forest, comparado con una regresión logística. Se valida con validación cruzada por bloques de 20 km, para
que el modelo nunca se evalúe con depósitos vecinos de los que usó al entrenar. Las clases se definen por área: el 5 % de Antioquia con
mayor puntaje es muy alta.</p>
<p class="nota"><b>Lo que no funcionó.</b> Entrenado solo dentro del distrito, el modelo no superaba el azar (AUC 0,38 a 0,64): todo el
recuadro es terreno aurífero y no había con qué comparar. Los índices de alteración de Sentinel-2 (arcillas y óxidos) marcaban el suelo
removido por las minas existentes, no la alteración hidrotermal, así que se sacaron.</p>
<p class="nota"><b>Limitaciones.</b> La capacidad del modelo es modesta (AUC {n(rf['auc_media'], 2)}). Faltan las capas que más usa la
exploración: geoquímica de sedimentos, aeromagnetometría y cartografía estructural de detalle. Las fallas están a escala 1:1.000.000.
Los depósitos conocidos se concentran donde hubo más exploración y acceso. Un puntaje alto indica parecido con los depósitos
conocidos, no la existencia de un depósito.</p>
<footer>Fuentes: depósitos minerales, Mapa Geológico de Colombia 2023 y fallas (Servicio Geológico Colombiano, CC BY 4.0); Mineral
Resources Data System (USGS); títulos mineros vigentes (Agencia Nacional de Minería, AnnA Minería); Copernicus DEM GLO-90 (ESA, vía AWS
Open Data); límites municipales (DANE vía geoBoundaries). Ejercicio de análisis con datos abiertos: no reemplaza la exploración en campo
ni los estudios del SGC. <a href="https://github.com/ShorlyL99/prospectividad-oro-segovia">Código y método</a>.</footer></body></html>"""


def main():
    INFORME.mkdir(exist_ok=True)
    val = json.loads((SALIDAS / "validacion.json").read_text(encoding="utf-8"))
    with rasterio.open(SALIDAS / "clases.tif") as s:
        clases, perfil = s.read(1), s.profile
    with rasterio.open(SALIDAS / "prospectividad.tif") as s:
        puntaje = s.read(1)
    muni = gpd.read_file(DATOS / "municipios.geojson").to_crs(perfil["crs"])
    distrito = muni[muni.municipio.isin(DISTRITO)]
    assert len(distrito) == len(DISTRITO), distrito.municipio.tolist()
    titulos = gpd.read_file(DATOS / "titulos.geojson").to_crs(perfil["crs"])
    depositos = gpd.read_file(DATOS / "depositos.geojson").to_crs(perfil["crs"])
    geologia = gpd.read_file(DATOS / "geologia.geojson").to_crs(perfil["crs"])
    b = blancos(clases, puntaje, perfil, distrito, titulos, depositos, geologia)
    b.to_crs(4326).to_file(SALIDAS / "blancos.geojson")
    dentro = rasterize(((g, 1) for g in distrito.geometry), clases.shape, transform=perfil["transform"]).astype(bool)
    dist_clases = {k: float((clases[dentro] == k).mean()) for k in (1, 2, 3, 4)}
    n_dep = int(depositos.within(distrito.union_all()).sum())
    figuras(val)
    (INFORME / "index.html").write_text(html(val, b, dist_clases, n_dep, mapa(clases, perfil, distrito, titulos, depositos, b)),
                                        encoding="utf-8")
    print(b.drop(columns="geometry").head(15).to_string(index=False))
    print(f"{len(b)} blancos; distrito por clase {dist_clases}; {n_dep} depósitos en el distrito")


if __name__ == "__main__":
    main()
