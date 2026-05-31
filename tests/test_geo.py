"""Tests de la capa geografica: enrutamiento maritimo y reenrutamiento."""
from tgflow.data.geo import COUNTRY_PORTS, country_isos, get_network


def test_red_conexa():
    """Todo par de paises tiene una ruta maritima (grafo conexo)."""
    net = get_network()
    isos = country_isos()
    assert net.route("CHN", "DEU") is not None
    faltan = [(a, b) for a in isos[:8] for b in isos[:8]
              if a != b and net.route(a, b) is None]
    assert not faltan, f"sin ruta: {faltan}"


def test_ruta_asia_europa_pasa_por_suez_y_malaca():
    net = get_network()
    cps = net.route_chokepoints("CHN", "DEU")
    assert "Strait of Malacca" in cps
    assert "Suez Canal" in cps


def test_golfo_depende_de_hormuz():
    net = get_network()
    assert "Strait of Hormuz" in net.route_chokepoints("ARE", "JPN")
    assert "Strait of Hormuz" in net.route_chokepoints("QAT", "DEU")


def test_puertos_son_nodos_hoja():
    """La ruta entre dos paises no atraviesa el puerto de un tercer pais."""
    net = get_network()
    path = net.route("SAU", "JPN")
    intermedios = path[1:-1]
    otros_puertos = set(COUNTRY_PORTS) - {"SAU", "JPN"}
    assert not (set(intermedios) & otros_puertos)


def test_reenrutamiento_por_cierre_mar_rojo():
    """Cerrar Suez+Bab-el-Mandeb cambia la ruta y aumenta la distancia."""
    net = get_network()
    blocked = frozenset({"Suez Canal", "Bab-el-Mandeb"})
    d0 = net.route_distance_km("IND", "GBR")
    d1 = net.route_distance_km("IND", "GBR", blocked)
    assert d1 > d0
    assert "Suez Canal" not in net.route_chokepoints("IND", "GBR", blocked)
