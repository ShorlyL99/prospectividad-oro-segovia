# Prospectividad de oro filoniano · Segovia-Remedios

Mapa de prospectividad mineral para oro en vetas en el distrito Segovia-Remedios, en el nordeste antioqueño. Un modelo de machine learning aprende cómo es el entorno geológico de los depósitos de oro conocidos de Antioquia, marca las zonas que se le parecen y entrega **blancos de exploración** dentro del distrito.

Es el tipo de producto con el que una empresa de exploración o una entidad como el SGC decide dónde concentrar la cartografía de detalle, la geoquímica y las perforaciones.

**Ver el informe:** [shorlyl99.github.io/prospectividad-oro-segovia/informe/](https://shorlyl99.github.io/prospectividad-oro-segovia/informe/)

![Curva de predicción: depósitos no vistos capturados según el área](salidas/curva_prediccion.png)

## Resultados

- **Validación por bloques espaciales de 20 km:** AUC de 0,66.
  - El 5 % del área de Antioquia con mayor puntaje captura el **12 %** de los depósitos que el modelo no vio (2,4 veces lo esperado al azar).
  - El 35 % del área captura el **66 %**.
- **Chequeo independiente con 552 títulos de oro en explotación (ANM)**, que el modelo no usó para entrenar: la clase muy alta ocupa el 5 % de Antioquia pero tiene el **12,4 %** del área titulada (2,5 veces lo esperado).
- **En Segovia y Remedios,** el 6 % del área es de clase muy alta y el 15 % de clase alta.
- **36 blancos de clase muy alta de al menos 1 km²,** todos en el batolito de Segovia:
  - 16 tienen menos del 10 % de su área en títulos con oro;
  - 13 de esos están además a más de 3 km de cualquier depósito conocido. Son los candidatos menos explorados.

| Validación cruzada por bloques de 20 km | AUC | Depósitos en el 5 % del área | En el 15 % | En el 35 % |
|---|---|---|---|---|
| **Random forest** | **0,66 ± 0,04** | 12 % | 33 % | 66 % |
| Regresión logística | 0,65 ± 0,05 | 12 % | 31 % | 57 % |

La variable que más pesa es la **distancia al contacto de los intrusivos**, seguida de la elevación. Es coherente con el modelo geológico del distrito: vetas de cuarzo y sulfuros alojadas en el batolito de Segovia y en sus bordes.

![Importancia de las variables](salidas/importancia.png)

## Método

### 1. Insumos ([`descargar.py`](descargar.py))

| | |
|---|---|
| Ejemplos | 239 minas, depósitos y ocurrencias de oro de Antioquia: 48 del SGC (capa de depósitos minerales) y 191 de la base MRDS del USGS. Quedan fuera los aluviones (los que caen en depósitos cuaternarios) y los pórfidos de cobre. Los duplicados entre fuentes se eliminan por celdas de 500 m |
| Geología | Unidades cronoestratigráficas 2023 y fallas del Mapa Geológico de Colombia (SGC) |
| Relieve | Copernicus DEM GLO-90, remuestreado a la malla del modelo: 200 m en EPSG:9377 |
| Validación externa | Títulos mineros vigentes con oro de la ANM (AnnA Minería) |

### 2. Modelo ([`modelo.py`](modelo.py))

- **Variables:**
  - grupo de roca y unidad del mapa geológico;
  - distancia al contacto de los intrusivos;
  - distancia a las fallas (todas y las de rumbo norte-sur, como Otú y Nus);
  - densidad de fallas en ventanas de 5 km;
  - elevación, pendiente y relieve local.
- **Muestras:** cada depósito aporta su píxel y los 8 vecinos, porque las coordenadas tienen errores de hasta un kilómetro. El fondo son 10.000 píxeles al azar a más de 1 km de cualquier depósito.
- **Modelos:** random forest, comparado con una regresión logística.
- **Validación:** validación cruzada con bloques espaciales de 20 km (`GroupKFold`). Para cada depósito no visto se mide en qué fracción del área con mayor puntaje cae; con eso se arma la curva de predicción. La importancia de cada variable se mide por permutación en los bloques de prueba.
- **Clases por área:** muy alta es el 5 % de Antioquia con mayor puntaje; alta, del 5 al 15 %; media, del 15 al 35 %.

### 3. Informe ([`informe.py`](informe.py))

Un **blanco** es una zona continua de clase muy alta de al menos 1 km² dentro de Segovia o Remedios. Para cada blanco se calcula:
- qué parte de su área tiene títulos con oro;
- la distancia al depósito conocido más cercano;
- la unidad geológica dominante.

El informe trae el mapa interactivo, la tabla de blancos y la validación.

> **Lo que no funcionó.**
> - **Entrenar solo dentro del distrito:** el modelo no superaba el azar (AUC entre 0,38 y 0,64). Todas las unidades del recuadro tienen oro, así que no había terreno estéril con qué comparar. Por eso el modelo se entrena en toda Antioquia y el informe se enfoca en el distrito.
> - **Índices de alteración de Sentinel-2 (arcillas y óxidos de hierro):** donde hay depósitos, el NDVI y el índice de arcillas eran *más bajos* que en el resto. Marcaban el suelo removido por las minas existentes, no la alteración hidrotermal, así que se sacaron.

## Uso

scikit-learn no carga en entornos nuevos de Windows en el equipo donde se desarrolló (el Control de aplicaciones bloquea sus DLL), así que el proyecto corre en Linux. En Windows sirve WSL:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python descargar.py       # insumos de toda Antioquia (37 MB, unos minutos)
.venv/bin/python modelo.py          # entrena, valida y guarda los mapas en salidas/ (unos 5 minutos)
.venv/bin/python informe.py         # blancos e informe HTML en informe/
.venv/bin/python test_modelo.py     # pruebas de las clases, distancias, rumbos y grupos de roca
```

## Estructura

```
descargar.py           depósitos (SGC y MRDS), títulos (ANM), geología, fallas, municipios y DEM
modelo.py              variables, muestras, validación por bloques espaciales, mapa y clases
informe.py             blancos de exploración, figuras e informe HTML
test_modelo.py         pruebas
salidas/               puntaje y clases (GeoTIFF), blancos (GeoJSON), validación, importancia y figuras
informe/               informe HTML, publicado con GitHub Pages
```

## Limitaciones

- **La capacidad del modelo es modesta** (AUC 0,66). Faltan las capas que más usa la exploración real: geoquímica de sedimentos, aeromagnetometría y cartografía estructural de detalle. Las fallas disponibles están a escala 1:1.000.000.
- **Sesgo de exploración:** los depósitos conocidos se concentran donde hubo más exploración y acceso. El modelo aprende en parte dónde se ha buscado.
- **Ubicaciones imprecisas:** las coordenadas de MRDS vienen redondeadas a cerca de 1 km.
- **Un puntaje alto indica parecido con los depósitos conocidos, no la existencia de un depósito.** Los blancos son áreas para verificar en campo.
- **No hay revisión de restricciones:** que un blanco no tenga título no significa que esté disponible. Puede haber áreas protegidas, zonas de reserva o territorios étnicos.
- Es un ejercicio de análisis con datos abiertos y **no reemplaza la exploración en campo** ni los estudios del SGC.

## Próximos pasos

- Agregar la geoquímica de sedimentos del SGC cuando estén disponibles los valores por muestra (el servicio público solo trae las ubicaciones).
- Agregar aeromagnetometría para seguir los intrusivos y las estructuras bajo la cobertura.
- Extraer lineamientos del DEM a escala de distrito para reemplazar las fallas regionales.
- Cruzar los blancos con el RUNAP y las zonas de reserva para separar los que realmente se pueden explorar.

## Fuentes de los datos

- Servicio Geológico Colombiano: depósitos minerales, Mapa Geológico de Colombia 2023 (unidades cronoestratigráficas) y fallas (servicios ArcGIS públicos, CC BY 4.0).
- Mineral Resources Data System (MRDS), U.S. Geological Survey.
- Títulos mineros vigentes: Agencia Nacional de Minería, AnnA Minería (servicio ArcGIS público). No se descargan los nombres de los titulares.
- Copernicus DEM GLO-90 (ESA), desde AWS Open Data.
- Límites municipales del DANE, vía [geoBoundaries](https://www.geoboundaries.org) (CC BY 4.0).
- Mapas base del informe: Esri World Imagery y World Topographic Map.

---
Autoría: Shorly López Pérez, ingeniería geológica y maestría en Ingeniería Analítica (Universidad Nacional de Colombia).
