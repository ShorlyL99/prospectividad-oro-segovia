"""Insumos del modelo de prospectividad de oro filoniano (se corre una vez).

    python descargar.py

El modelo se entrena en toda Antioquia, para que tenga terreno estéril con qué comparar, y el informe se
enfoca en el distrito Segovia-Remedios. Deja en datos/:
  depositos.geojson   minas, depósitos y ocurrencias de oro (SGC y USGS MRDS), sin aluviones ni pórfidos
  titulos.geojson     títulos mineros vigentes con oro (ANM): validación independiente
  geologia.geojson    unidades cronoestratigráficas 2023 (SGC)
  fallas.geojson      fallas del Mapa Geológico de Colombia (SGC)
  municipios.geojson  municipios de Antioquia (geoBoundaries)
  dem.tif             Copernicus GLO-90 en la malla del modelo (200 m, EPSG:9377)
"""
import io
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import requests
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject

DATOS = Path(__file__).parent / "datos"
CRS, RES = "EPSG:9377", 200
SGC = "https://services1.arcgis.com/Og2nrTKe5bptW02d/arcgis/rest/services"
ANM = "https://annamineria.anm.gov.co/annageo/rest/services/SIGM/TenureLayers/MapServer/4"
MRDS = "https://mrdata.usgs.gov/services/wfs/mrds"
GEOBOUNDARIES = "https://www.geoboundaries.org/api/current/gbOpen/COL/{}/"


def arcgis(url, bbox, campos="*", donde="1=1"):
    """Entidades de una capa ArcGIS que tocan el bbox (lon/lat), paginando."""
    feats = []
    while True:  # se lee el JSON a mano: GDAL intenta seguir solo la paginación de ArcGIS y falla
        r = requests.get(f"{url}/query", timeout=300, params={
            "where": donde, "geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": campos, "outSR": 4326,
            "f": "geojson", "resultOffset": len(feats)})
        r.raise_for_status()
        datos = r.json()
        if "error" in datos:
            raise RuntimeError(f"{url}: {datos['error']}")
        feats += datos.get("features", [])
        if not datos.get("features") or not datos.get("properties", {}).get("exceededTransferLimit"):
            return gpd.GeoDataFrame.from_features(feats, crs=4326)


def geoboundaries(nivel):
    url = requests.get(GEOBOUNDARIES.format(nivel), timeout=60).json()["simplifiedGeometryGeoJSON"]
    r = requests.get(url, timeout=300)  # geoBoundaries rechaza el cliente urllib de geopandas (403)
    r.raise_for_status()
    return gpd.read_file(io.BytesIO(r.content))


def mrds(bbox):
    """Sitios con oro de la base MRDS del USGS (WFS en GML; las coordenadas vienen redondeadas a ~1 km)."""
    r = requests.get(MRDS, timeout=300, params={
        "service": "WFS", "version": "1.1.0", "request": "GetFeature", "typeName": "mrds",
        "bbox": f"{bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]},EPSG:4326"})
    r.raise_for_status()
    ns = {"ms": "http://mapserver.gis.umn.edu/mapserver", "gml": "http://www.opengis.net/gml"}
    filas = []
    for s in ET.fromstring(r.content).iterfind(".//ms:mrds", ns):
        minerales = (s.findtext("ms:code_list", "", ns) or "").split()
        # shortcut: sin el tipo de depósito en el WFS, se descartan los de cobre o molibdeno como principal (pórfidos)
        if "AU" not in minerales or minerales[0] in ("CU", "MO"):
            continue
        lat, lon = map(float, s.findtext(".//gml:pos", "", ns).split())
        filas.append({"nombre": s.findtext("ms:site_name", "", ns), "estado": s.findtext("ms:dev_stat", "", ns),
                      "fuente": "USGS MRDS", "lon": lon, "lat": lat})
    return pd.DataFrame(filas)


def depositos(bbox, antioquia, geologia):
    sgc = arcgis(f"{SGC}/Depósitos_Minerales/FeatureServer/0", bbox, "ID_NOM_DEP,IG_EST,CB_D_CLAS_",
                 "PR_PPAL_1 LIKE 'Oro%'")
    sgc = sgc[~sgc.CB_D_CLAS_.fillna("").str.contains("rfido|Placer|aluvi", case=False)]
    sgc = pd.DataFrame({"nombre": sgc.ID_NOM_DEP, "estado": sgc.IG_EST, "fuente": "SGC",
                        "lon": sgc.geometry.x, "lat": sgc.geometry.y})
    t = pd.concat([sgc, mrds(bbox)], ignore_index=True)
    g = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    g = g[g.within(antioquia)]
    # los que caen en depósitos cuaternarios son aluviones (MRDS no trae el tipo)
    roca = gpd.sjoin(g, geologia[["SimboloUC", "geometry"]], how="left").groupby(level=0).SimboloUC.first()
    g = g[~roca.reindex(g.index).fillna("").str.strip().str.startswith("Q")]
    # el mismo depósito puede estar en las dos fuentes: se deja uno por celda de 500 m
    m = g.to_crs(CRS)
    clave = (m.geometry.x // 500).astype(int).astype(str) + "_" + (m.geometry.y // 500).astype(int).astype(str)
    return g[~clave.duplicated()].reset_index(drop=True)


def dem(bbox, destino):
    """Copernicus GLO-90 recortado al bbox y reproyectado a la malla del modelo."""
    fuentes = []
    for lat in range(int(bbox[1]), int(bbox[3]) + 1):
        for lon in range(int(bbox[0]) - 1, int(bbox[2])):
            nombre = f"Copernicus_DSM_COG_30_N{lat:02d}_00_W{-lon:03d}_00_DEM"
            url = f"https://copernicus-dem-90m.s3.amazonaws.com/{nombre}/{nombre}.tif"
            if requests.head(url, timeout=30).status_code == 200:  # las teselas de mar no existen
                fuentes.append(rasterio.open(f"/vsicurl/{url}"))
    mosaico, transf = merge(fuentes, bounds=bbox)
    h, w = mosaico.shape[1:]
    t, ancho, alto = calculate_default_transform(fuentes[0].crs, CRS, w, h, *bbox, resolution=RES)
    perfil = {"driver": "GTiff", "crs": CRS, "transform": t, "width": ancho, "height": alto, "count": 1,
              "dtype": "float32", "nodata": -9999, "compress": "deflate"}
    with rasterio.open(destino, "w", **perfil) as out:
        reproject(mosaico, rasterio.band(out, 1), src_transform=transf, src_crs=fuentes[0].crs,
                  dst_transform=t, dst_crs=CRS, resampling=Resampling.average, dst_nodata=-9999)


def main():
    DATOS.mkdir(exist_ok=True)
    antioquia = geoboundaries("ADM1").query("shapeName.str.contains('Antioquia')", engine="python").union_all()
    bbox = tuple(round(v, 2) for v in antioquia.bounds)
    adm2 = geoboundaries("ADM2")
    muni = adm2[adm2.representative_point().within(antioquia)][["shapeName", "geometry"]]
    muni.rename(columns={"shapeName": "municipio"}).to_file(DATOS / "municipios.geojson")
    print(f"{len(muni)} municipios, bbox {bbox}")
    for nombre, url in {"geologia": f"{SGC}/Unidades_Cronoestratigráficas_2023/FeatureServer/0",
                        "fallas": f"{SGC}/MAPAGEOLOGIA/FeatureServer/1"}.items():
        capa = arcgis(url, bbox)
        capa.to_file(DATOS / f"{nombre}.geojson")
        print(nombre, len(capa))
    d = depositos(bbox, antioquia, gpd.read_file(DATOS / "geologia.geojson"))
    d.to_file(DATOS / "depositos.geojson")
    print(f"{len(d)} depósitos de oro filoniano ({d.fuente.value_counts().to_dict()})")
    t = arcgis(ANM, bbox, "CODIGO_EXPEDIENTE,MODALIDAD,ETAPA,MINERALES,AREA_HA", "MINERALES LIKE '%ORO%'")
    t.to_file(DATOS / "titulos.geojson")
    print(f"{len(t)} títulos con oro")
    dem(bbox, DATOS / "dem.tif")
    print("DEM listo")


if __name__ == "__main__":
    main()
