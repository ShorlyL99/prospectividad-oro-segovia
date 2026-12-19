"""Pruebas de las piezas del modelo de prospectividad: python test_modelo.py"""
import numpy as np
from shapely.geometry import LineString

from modelo import clases, distancia_km, grupo, percentil_area, rumbo

assert grupo("J-Pi") == "plutonica" and grupo("T-Mbg") == "metamorfica" and grupo("Q-al") == "cuaternario"
assert grupo("K2-Vm") == "volcanica" and grupo("n4n6-Sc") == "sedimentaria"

assert abs(rumbo(LineString([(0, 0), (0, 10)])) - 0) < 1e-9  # norte-sur
assert abs(rumbo(LineString([(0, 0), (10, 0)])) - 90) < 1e-9  # este-oeste
assert abs(rumbo(LineString([(0, 10), (0, 0)])) - 0) < 1e-9  # la dirección del trazo no importa

m = np.zeros((1, 5), bool)
m[0, 0] = True
assert np.allclose(distancia_km(m, 200), [0, 0.2, 0.4, 0.6, 0.8])

# 100 píxeles con puntajes 0..99: el más alto está en el 1 % del área, el más bajo en el 100 %
mapa = np.arange(100, dtype="float32").reshape(10, 10)
valido = np.ones_like(mapa, bool)
assert np.isclose(percentil_area(mapa, valido, np.array([99.0]))[0], 0.01)
assert np.isclose(percentil_area(mapa, valido, np.array([0.0]))[0], 1.0)

c = clases(mapa, valido)
assert (c == 4).sum() == 5 and (c == 3).sum() == 10 and (c == 2).sum() == 20 and (c == 1).sum() == 65
assert c.flat[99] == 4 and c.flat[0] == 1
valido[0, 0] = False  # fuera de Antioquia queda sin clase
assert clases(mapa, valido)[0, 0] == 0
print("ok")
