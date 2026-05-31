"""Geografia maritima: chokepoints, red oceanica de waypoints y enrutamiento.

Modelamos el oceano mundial como un grafo no dirigido de *waypoints* (centroides
de cuencas) y *chokepoints* (canales/estrechos con capacidad limitada). Cada pais
se conecta a una o varias cuencas-puerta ("gateways"). La ruta maritima dominante
entre dos paises es el camino de minima distancia (Dijkstra sobre distancias de
gran circulo). Los chokepoints atravesados por esa ruta determinan la exposicion
logistica y permiten asignar el trafico del simulador AIS.

Bajo un shock se pueden *bloquear* chokepoints y recalcular la ruta (p.ej. el
desvio Asia-Europa por el Cabo de Buena Esperanza cuando se cierra el Mar Rojo).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import networkx as nx

from ..utils import haversine_km

# --------------------------------------------------------------------------- #
# Chokepoints: (lat, lon, capacidad nominal en transitos/dia, tipo)
# La capacidad calibra la congestion del simulador. El Cabo de Buena Esperanza
# se modela como alternativa no restringida (capacidad muy alta).
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Chokepoint:
    name: str
    lat: float
    lon: float
    capacity: float          # transitos/dia nominales
    kind: str                # canal | estrecho | cabo


CHOKEPOINTS: dict[str, Chokepoint] = {
    cp.name: cp
    for cp in [
        Chokepoint("Suez Canal", 30.50, 32.35, 70, "canal"),
        Chokepoint("Panama Canal", 9.10, -79.70, 36, "canal"),
        Chokepoint("Strait of Malacca", 2.50, 101.50, 200, "estrecho"),
        Chokepoint("Strait of Hormuz", 26.60, 56.30, 110, "estrecho"),
        Chokepoint("Bab-el-Mandeb", 12.60, 43.40, 60, "estrecho"),
        Chokepoint("Strait of Gibraltar", 35.95, -5.60, 300, "estrecho"),
        Chokepoint("Bosphorus", 41.10, 29.05, 130, "estrecho"),
        Chokepoint("Taiwan Strait", 24.50, 119.50, 240, "estrecho"),
        Chokepoint("Danish Straits", 56.00, 11.50, 100, "estrecho"),
        Chokepoint("English Channel", 50.80, 1.40, 500, "estrecho"),
        Chokepoint("Cape of Good Hope", -34.80, 20.00, 100000, "cabo"),
    ]
}

# --------------------------------------------------------------------------- #
# Waypoints: centroides de cuencas oceanicas (lat, lon)
# --------------------------------------------------------------------------- #
WAYPOINTS: dict[str, tuple[float, float]] = {
    "NATL_W": (38.0, -60.0),   # Atlantico N occidental (costa este EEUU)
    "NATL_E": (44.0, -12.0),   # Atlantico N oriental (aproximacion a Europa)
    "CARIB": (16.0, -76.0),    # Caribe
    "SATL": (-25.0, -8.0),     # Atlantico Sur
    "NSEA": (56.0, 2.0),       # Mar del Norte
    "BALTIC": (58.0, 19.0),    # Mar Baltico
    "MEDW": (38.0, 4.0),       # Mediterraneo occidental
    "MEDE": (34.0, 28.0),      # Mediterraneo oriental
    "BLACK": (43.0, 34.0),     # Mar Negro
    "REDS": (20.0, 38.0),      # Mar Rojo
    "GULF": (27.0, 51.0),      # Golfo Persico
    "ARAB": (14.0, 62.0),      # Mar Arabigo
    "INDW": (-26.0, 56.0),     # Indico SO (ruta del Cabo)
    "INDE": (6.0, 88.0),       # Golfo de Bengala / Indico E
    "SCS": (10.0, 113.0),      # Mar de China Meridional
    "SEASIA": (-2.0, 119.0),   # Archipielago del SE asiatico
    "ECS": (30.0, 125.0),      # Mar de China Oriental
    "NPAC": (32.0, 180.0),     # Pacifico N central
    "NPAC_E": (36.0, -135.0),  # Pacifico NE (costa oeste EEUU/Canada)
    "EPAC": (10.0, -100.0),    # Pacifico E (aproximacion a Panama)
    "SPAC": (-25.0, 175.0),    # Pacifico Sur
    "AUSW": (-28.0, 112.0),    # Oceano frente a Australia O
}

# --------------------------------------------------------------------------- #
# Aristas de la red maritima. Una arista puede pasar por un chokepoint, que se
# inserta como nodo intermedio: (A, chokepoint, B). Si no, conexion directa (A, B).
# --------------------------------------------------------------------------- #
_SEA_EDGES: list[tuple[str, ...]] = [
    # --- Atlantico / Europa ---
    ("NATL_W", "NATL_E"),
    ("NATL_W", "CARIB"),
    ("NATL_E", "English Channel", "NSEA"),
    ("NATL_E", "Strait of Gibraltar", "MEDW"),
    ("NSEA", "Danish Straits", "BALTIC"),
    ("MEDW", "MEDE"),
    ("MEDE", "Suez Canal", "REDS"),
    ("MEDE", "Bosphorus", "BLACK"),
    # --- Mar Rojo / Indico ---
    ("REDS", "Bab-el-Mandeb", "ARAB"),
    ("ARAB", "Strait of Hormuz", "GULF"),
    ("ARAB", "INDE"),
    ("ARAB", "INDW"),
    ("INDE", "INDW"),
    ("INDE", "Strait of Malacca", "SCS"),
    ("INDW", "Cape of Good Hope", "SATL"),
    ("SATL", "NATL_E"),
    ("SATL", "NATL_W"),
    # --- Pacifico / Asia ---
    ("SCS", "SEASIA"),
    ("SCS", "Taiwan Strait", "ECS"),
    ("SEASIA", "ECS"),
    ("SEASIA", "SPAC"),
    ("SEASIA", "AUSW"),
    ("AUSW", "INDE"),
    ("AUSW", "INDW"),
    ("ECS", "NPAC"),
    ("NPAC", "NPAC_E"),
    ("NPAC", "EPAC"),
    ("NPAC_E", "EPAC"),
    ("EPAC", "Panama Canal", "CARIB"),
    ("SPAC", "NPAC"),
    ("SPAC", "EPAC"),
]

# --------------------------------------------------------------------------- #
# Paises: puerto representativo (lat, lon) y cuencas-puerta (gateways).
# Un pais puede tener varias puertas (p.ej. EEUU: Atlantico, Pacifico, Caribe).
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Port:
    iso: str
    lat: float
    lon: float
    gateways: tuple[str, ...]


COUNTRY_PORTS: dict[str, Port] = {
    p.iso: p
    for p in [
        Port("USA", 38.0, -74.0, ("NATL_W", "NPAC_E", "CARIB")),
        Port("CAN", 45.0, -63.0, ("NATL_W", "NPAC_E")),
        Port("MEX", 19.0, -96.0, ("CARIB", "EPAC")),
        Port("BRA", -23.0, -43.0, ("SATL",)),
        Port("CHL", -33.0, -71.5, ("EPAC", "SPAC")),
        Port("ARG", -34.6, -58.4, ("SATL",)),
        Port("DEU", 53.5, 8.5, ("NSEA",)),
        Port("FRA", 49.0, 0.1, ("NATL_E", "NSEA")),
        Port("ITA", 40.8, 14.2, ("MEDW", "MEDE")),
        Port("ESP", 37.2, -6.0, ("MEDW", "NATL_E")),
        Port("NLD", 51.95, 4.1, ("NSEA",)),
        Port("BEL", 51.3, 3.2, ("NSEA",)),
        Port("GBR", 51.5, 1.0, ("NSEA", "NATL_E")),
        Port("IRL", 53.3, -6.2, ("NATL_E",)),
        Port("CHE", 47.4, 8.5, ("NSEA",)),       # sin litoral -> via Rotterdam
        Port("SWE", 57.7, 11.9, ("BALTIC", "NSEA")),
        Port("POL", 54.4, 18.6, ("BALTIC",)),
        Port("TUR", 40.9, 29.1, ("BLACK", "MEDE")),
        Port("RUS", 59.9, 30.3, ("BALTIC", "NPAC", "BLACK")),  # San Petersburgo, Vladivostok, Novorossiysk
        Port("CHN", 31.2, 121.5, ("ECS", "SCS")),
        Port("JPN", 35.4, 139.8, ("NPAC", "ECS")),
        Port("KOR", 35.1, 129.0, ("ECS", "NPAC")),
        Port("TWN", 25.1, 121.6, ("ECS", "SCS")),
        Port("IND", 19.0, 72.8, ("ARAB", "INDE")),
        Port("SGP", 1.3, 103.8, ("SCS", "INDE")),
        Port("VNM", 10.8, 106.7, ("SCS",)),
        Port("THA", 13.7, 100.5, ("SCS", "INDE")),
        Port("MYS", 3.0, 101.4, ("SCS", "INDE")),
        Port("IDN", -6.1, 106.8, ("SEASIA", "SCS")),
        Port("AUS", -33.0, 151.2, ("SPAC", "AUSW")),
        Port("SAU", 21.5, 39.2, ("REDS", "GULF")),
        Port("ARE", 25.0, 55.1, ("GULF",)),
        Port("QAT", 25.3, 51.5, ("GULF",)),
        Port("IRN", 29.0, 50.6, ("GULF",)),
        Port("EGY", 31.2, 32.3, ("MEDE", "REDS")),
        Port("ZAF", -33.9, 18.4, ("SATL", "INDW")),
        Port("NGA", 6.4, 3.4, ("SATL",)),
    ]
}


# --------------------------------------------------------------------------- #
# Construccion del grafo maritimo
# --------------------------------------------------------------------------- #
@dataclass(eq=False)  # eq=False -> hash por identidad (necesario para lru_cache)
class SeaNetwork:
    """Grafo de la red maritima con enrutamiento por minima distancia."""

    graph: nx.Graph = field(default_factory=nx.Graph)

    def __post_init__(self):
        if self.graph.number_of_nodes() == 0:
            self._build()

    def _coord(self, node: str) -> tuple[float, float]:
        if node in CHOKEPOINTS:
            cp = CHOKEPOINTS[node]
            return (cp.lat, cp.lon)
        if node in WAYPOINTS:
            return WAYPOINTS[node]
        if node in COUNTRY_PORTS:
            p = COUNTRY_PORTS[node]
            return (p.lat, p.lon)
        raise KeyError(node)

    def _add_edge(self, a: str, b: str) -> None:
        la, lo = self._coord(a)
        lb, lob = self._coord(b)
        self.graph.add_edge(a, b, weight=haversine_km(la, lo, lb, lob))

    def _build(self) -> None:
        g = self.graph
        # nodos: waypoints + chokepoints
        for name in WAYPOINTS:
            g.add_node(name, kind="waypoint")
        for name, cp in CHOKEPOINTS.items():
            g.add_node(name, kind="chokepoint", capacity=cp.capacity)
        # aristas de la red oceanica (insertando chokepoints intermedios)
        for edge in _SEA_EDGES:
            if len(edge) == 2:
                self._add_edge(edge[0], edge[1])
            elif len(edge) == 3:
                a, cp, b = edge
                self._add_edge(a, cp)
                self._add_edge(cp, b)
            else:
                raise ValueError(f"Arista mal formada: {edge}")
        # puertos de paises conectados a sus cuencas-puerta
        for iso, port in COUNTRY_PORTS.items():
            g.add_node(iso, kind="port")
            for gw in port.gateways:
                self._add_edge(iso, gw)

    # -- enrutamiento ------------------------------------------------------ #
    def _routing_graph(self, a: str, b: str, blocked: frozenset[str]) -> nx.Graph:
        """Subgrafo navegable: waypoints + chokepoints + {a, b}.

        Los puertos de *otros* paises se excluyen para que NO actuen como
        nodos de paso (un barco no atraviesa el puerto de un tercer pais).
        """
        endpoints = {a, b}
        allowed = [
            n
            for n in self.graph
            if n not in blocked and (n not in COUNTRY_PORTS or n in endpoints)
        ]
        return self.graph.subgraph(allowed)

    @lru_cache(maxsize=8192)
    def _shortest_path(self, a: str, b: str, blocked: frozenset[str]) -> list[str] | None:
        g = self._routing_graph(a, b, blocked)
        if a not in g or b not in g:
            return None
        try:
            return nx.shortest_path(g, a, b, weight="weight")
        except nx.NetworkXNoPath:
            return None

    def route(
        self, origin: str, dest: str, blocked: frozenset[str] | None = None
    ) -> list[str] | None:
        """Camino completo (nodos) entre dos paises; None si no hay ruta maritima."""
        return self._shortest_path(origin, dest, blocked or frozenset())

    def route_chokepoints(
        self, origin: str, dest: str, blocked: frozenset[str] | None = None
    ) -> list[str]:
        """Chokepoints atravesados por la ruta dominante origin->dest."""
        path = self.route(origin, dest, blocked)
        if not path:
            return []
        return [n for n in path if n in CHOKEPOINTS]

    def route_distance_km(
        self, origin: str, dest: str, blocked: frozenset[str] | None = None
    ) -> float:
        path = self.route(origin, dest, blocked)
        if not path or len(path) < 2:
            return 0.0
        return float(
            sum(
                self.graph[path[i]][path[i + 1]]["weight"]
                if (path[i], path[i + 1]) in self.graph.edges
                else haversine_km(*self._coord(path[i]), *self._coord(path[i + 1]))
                for i in range(len(path) - 1)
            )
        )


# Singleton perezoso (la construccion del grafo es barata pero reutilizable)
_NETWORK: SeaNetwork | None = None


def get_network() -> SeaNetwork:
    global _NETWORK
    if _NETWORK is None:
        _NETWORK = SeaNetwork()
    return _NETWORK


def chokepoint_names() -> list[str]:
    return list(CHOKEPOINTS.keys())


def country_isos() -> list[str]:
    return list(COUNTRY_PORTS.keys())
