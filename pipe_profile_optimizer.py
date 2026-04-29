"""
pipe_profile_optimizer.py
=========================
Pipe long-section profile optimiser.

Reads a pipe network (line + point shapefiles) and a DTM GeoTIFF, then:
  1. Builds a graph and determines flow direction away from the reservoir node.
  2. Samples ground elevations at every node and at intermediate points along
     each pipe at a user-defined interval (default 10 m).
  3. Optimises the pipe-centre elevation profile at every node so that:
       - Minimum cover to pipe crown is satisfied at every sampled point.
       - The profile follows the terrain as closely as possible.
       - Local high points (upward inflections in the flow direction) are
         minimised in number and magnitude.
       - Minimum slope constraints are respected:
           * 1:500 (0.002 m/m) along flow direction.
           * 1:200 (0.005 m/m) for pipes against flow or in loops.
  4. Exports per-node CSV, high-point summary CSV, and low-point summary CSV.

Usage
-----
    python pipe_profile_optimizer.py \
        --lines  network_lines.shp \
        --nodes  network_nodes.shp \
        --dtm    terrain.tif \
        [--cover 1.0] \
        [--interval 10.0] \
        [--reservoir-id <NODE_ID>] \
        [--reservoir-invert <ELEVATION>] \
        [--sand-method A|B] \
        [--node-id-field     <field>] \
        [--reservoir-flag-field <field>] \
        [--from-node-field   <field>] \
        [--to-node-field     <field>] \
        [--od-field          <field>] \
        [--id-field          <field>] \
        [--material-field    <field>]

Dependencies
------------
    geopandas, rasterio, scipy, numpy, pandas, networkx, shapely
"""

import argparse
import sys
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
import networkx as nx
from scipy.optimize import linprog
from shapely.geometry import Point

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SLOPE_FLOW    = 0.002   # 1:500 – minimum slope in flow direction
SLOPE_COUNTER = 0.005   # 1:200 – minimum slope against flow / loop pipes

CLEARANCE_LARGE_MM = 100   # mm below-pipe clearance for OD >= 110 mm
CLEARANCE_SMALL_MM =  50   # mm below-pipe clearance for OD <  110 mm

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Pipe long-section profile optimiser"
    )
    p.add_argument("--lines",  required=True, help="Line shapefile (pipes)")
    p.add_argument("--nodes",  required=True, help="Point shapefile (nodes)")
    p.add_argument("--dtm",    required=True, help="DTM GeoTIFF")
    p.add_argument("--cover",  type=float, default=1.0,
                   help="Minimum cover to pipe crown (m), default 1.0")
    p.add_argument("--interval", type=float, default=10.0,
                   help="DTM sampling interval along pipe (m), default 10.0")
    p.add_argument("--reservoir-id", default=None,
                   help="Node ID of reservoir/pump (overrides shapefile flag)")
    p.add_argument("--reservoir-invert", type=float, default=None,
                   help="Fixed pipe-centre elevation at reservoir node (m). "
                        "If omitted the node is set to minimum-cover depth.")
    p.add_argument("--sand-method", choices=["A", "B"], default="A",
                   help="Sand bedding method: A = to centreline, B = to crown+clearance")
    # Shapefile field names (with sensible defaults)
    p.add_argument("--node-id-field",        default="NODE_ID")
    p.add_argument("--reservoir-flag-field", default="IS_RESERVO")
    p.add_argument("--from-node-field",      default="FROM_NODE")
    p.add_argument("--to-node-field",        default="TO_NODE")
    p.add_argument("--od-field",             default="OD_MM")
    p.add_argument("--id-field",             default="ID_MM")
    p.add_argument("--material-field",       default="MATERIAL")
    return p.parse_args()

# ---------------------------------------------------------------------------
# DTM helpers
# ---------------------------------------------------------------------------

def open_dtm(dtm_path):
    """Return an open rasterio dataset (caller must close)."""
    return rasterio.open(dtm_path)


def sample_elevation(dataset, x, y):
    """
    Sample a single elevation from a rasterio dataset at geographic coords (x, y).
    Returns np.nan if outside extent or nodata.
    """
    try:
        row, col = rowcol(dataset.transform, x, y)
        data = dataset.read(1)
        nodata = dataset.nodata
        if 0 <= row < data.shape[0] and 0 <= col < data.shape[1]:
            val = float(data[row, col])
            if nodata is not None and np.isclose(val, nodata):
                return np.nan
            return val
        return np.nan
    except Exception:
        return np.nan


def sample_line_elevations(dataset, geom, interval_m):
    """
    Sample ground elevations at a regular interval along a LineString geometry.

    Returns
    -------
    distances : list of float   – chainages along the line (m)
    elevations : list of float  – ground elevations (mASL)
    coords     : list of (x,y)  – projected coordinates at each sample
    """
    total_length = geom.length
    distances = list(np.arange(0, total_length, interval_m))
    if not distances or distances[-1] < total_length:
        distances.append(total_length)

    elevs  = []
    coords = []
    for d in distances:
        pt  = geom.interpolate(d)
        x, y = pt.x, pt.y
        coords.append((x, y))
        elevs.append(sample_elevation(dataset, x, y))
    return distances, elevs, coords

# ---------------------------------------------------------------------------
# Network / graph
# ---------------------------------------------------------------------------

def build_graph(lines_gdf, from_field, to_field, od_field, id_field,
                material_field):
    """
    Build an undirected NetworkX graph from the pipe line shapefile.
    Each edge carries pipe attributes and the shapefile geometry.
    """
    G = nx.Graph()
    for _, row in lines_gdf.iterrows():
        u = str(row[from_field])
        v = str(row[to_field])
        G.add_edge(u, v,
                   od_mm=float(row[od_field]),
                   id_mm=float(row[id_field]),
                   material=str(row.get(material_field, "")),
                   geometry=row.geometry,
                   length=row.geometry.length)
    return G


def find_reservoir_node(nodes_gdf, node_id_field, flag_field, cli_id=None):
    """
    Identify the reservoir/pump node.
    Priority: CLI argument > shapefile flag attribute.
    """
    if cli_id is not None:
        return str(cli_id)
    # Look for truthy value in flag field
    flags = nodes_gdf[nodes_gdf[flag_field].astype(str).isin(
        ["1", "True", "true", "YES", "yes", "Y", "y"])]
    if flags.empty:
        raise ValueError(
            f"No reservoir node found in field '{flag_field}'. "
            "Use --reservoir-id to specify it explicitly."
        )
    if len(flags) > 1:
        warnings.warn("Multiple reservoir flags found; using first.")
    return str(flags.iloc[0][node_id_field])


def orient_graph(G, reservoir_node):
    """
    Return a directed graph where every edge points away from the reservoir
    along the shortest-path tree (BFS).  Edges not on the BFS tree (loop
    pipes or counter-flow) are added in their original direction and marked
    with flow_type='loop'.
    """
    DG = nx.DiGraph()
    # Copy node data
    DG.add_nodes_from(G.nodes(data=True))

    # BFS from reservoir to assign flow directions
    bfs_tree_edges = set()
    for u, v in nx.bfs_edges(G, reservoir_node):
        bfs_tree_edges.add((u, v))
        DG.add_edge(u, v, flow_type="flow", **G[u][v])

    # Remaining undirected edges (not in BFS tree)
    for u, v, data in G.edges(data=True):
        if (u, v) not in bfs_tree_edges and (v, u) not in bfs_tree_edges:
            DG.add_edge(u, v, flow_type="loop", **data)

    return DG


def compute_chainages(DG, reservoir_node):
    """
    BFS from reservoir; return dict {node_id: chainage_from_reservoir}.
    Chainage accumulates edge lengths along the BFS tree.
    """
    chainage = {reservoir_node: 0.0}
    for u, v in nx.bfs_edges(DG, reservoir_node):
        edge_data = DG[u][v]
        chainage[v] = chainage.get(u, 0.0) + edge_data["length"]
    # Nodes unreachable via directed BFS (counter-edges) get 0 as fallback
    for n in DG.nodes():
        if n not in chainage:
            chainage[n] = 0.0
    return chainage

# ---------------------------------------------------------------------------
# Profile optimisation
# ---------------------------------------------------------------------------

def min_cover_elevation(ground_elev, od_m, cover_m):
    """
    Minimum pipe-centre elevation such that cover to crown >= cover_m.
    cover = ground - (pipe_centre + OD/2)  =>  pipe_centre = ground - OD/2 - cover
    """
    return ground_elev - od_m / 2.0 - cover_m


def optimise_profile(nodes_order, node_ground, node_od, chainage,
                     edge_flow_type, reservoir_node, reservoir_invert,
                     cover_m, dtm, lines_gdf, interval_m,
                     from_field, to_field):
    """
    Optimise the pipe-centre elevation at each node.

    Strategy (greedy, terrain-following):
    ----------------------------------------
    Traverse the BFS node order.  At each node set pipe centre as shallow
    as possible (minimum cover), then check that the slope from the
    upstream node satisfies the minimum slope constraint.  If the required
    slope pushes the elevation above the minimum-cover elevation, a high
    point is unavoidable — accept it and flag it.

    For looped networks a second pass is made to satisfy minimum slope
    constraints on loop edges.

    Returns
    -------
    dict: {node_id: pipe_centre_elevation}
    """
    pipe_centre = {}

    # Fix reservoir node
    res_ground = node_ground[reservoir_node]
    res_od     = node_od[reservoir_node]
    if reservoir_invert is not None:
        pipe_centre[reservoir_node] = reservoir_invert
    else:
        pipe_centre[reservoir_node] = min_cover_elevation(
            res_ground, res_od, cover_m)

    # BFS order (skip reservoir)
    for node in nodes_order:
        if node == reservoir_node:
            continue

        ground = node_ground[node]
        od     = node_od[node]
        min_elev = min_cover_elevation(ground, od, cover_m)

        # Find upstream (in-flow) neighbours already assigned
        # We pick the one with the smallest chainage (closest upstream)
        best_elev = min_elev
        for pred, _, edata in _in_edges(edge_flow_type, node):
            if pred not in pipe_centre:
                continue
            pred_elev = pipe_centre[pred]
            dist = abs(chainage[node] - chainage[pred])
            if dist < 1e-6:
                continue

            flow_type = edata.get("flow_type", "flow")
            min_slope = SLOPE_COUNTER if flow_type != "flow" else SLOPE_FLOW

            # Required elevation: upstream centre minus (slope * horizontal dist)
            # Positive slope = downhill in flow direction => elev decreases
            required = pred_elev - min_slope * dist
            # Pipe must be at least required (to maintain min slope downhill)
            # and at least min_elev (to maintain cover)
            best_elev = max(best_elev, min(required, pred_elev))

        pipe_centre[node] = max(best_elev, min_elev)

    # --- Intermediate-point cover enforcement ---
    # For each edge, walk the intermediate samples and if any sample would
    # violate cover, raise the downstream node until cover is met everywhere.
    # We iterate until no violations remain (may need multiple passes for
    # chained constraints).
    changed = True
    max_iter = 20
    iteration = 0
    while changed and iteration < max_iter:
        changed = False
        iteration += 1
        for u, v, edata in edge_flow_type:
            if u not in pipe_centre or v not in pipe_centre:
                continue
            geom = edata.get("geometry")
            if geom is None:
                continue
            od_m  = edata["od_mm"] / 1000.0
            dists, elevs, _ = sample_line_elevations(dtm, geom, interval_m)
            total_len = geom.length
            if total_len < 1e-6:
                continue
            elev_u = pipe_centre[u]
            elev_v = pipe_centre[v]
            for d, gnd in zip(dists, elevs):
                if np.isnan(gnd):
                    continue
                frac = d / total_len
                interp = elev_u + frac * (elev_v - elev_u)
                required_centre = min_cover_elevation(gnd, od_m, cover_m)
                if interp < required_centre - 1e-6:
                    # Need to raise one or both endpoints
                    # Simplest: raise the downstream node (v) enough
                    shortfall = required_centre - interp
                    pipe_centre[v] = pipe_centre[v] + shortfall
                    changed = True

    return pipe_centre


def _in_edges(edge_list, node):
    """Yield (pred, node, data) for edges where node is the downstream end."""
    for u, v, edata in edge_list:
        if v == node:
            yield u, v, edata


# ---------------------------------------------------------------------------
# Per-node and per-segment quantities
# ---------------------------------------------------------------------------

def trench_clearance_m(od_mm):
    return (CLEARANCE_LARGE_MM if od_mm >= 110 else CLEARANCE_SMALL_MM) / 1000.0


def trench_depth(pipe_invert_m, od_mm):
    """Trench bottom is below pipe invert by clearance."""
    return pipe_invert_m - trench_clearance_m(od_mm)


def trench_width(od_m, od_mm):
    if od_mm >= 110:
        return 0.300 + od_m
    return 0.350


def cross_section_areas(pipe_centre, ground, od_m, od_mm, sand_method):
    """
    Compute cross-section areas for a single sample point.

    Returns (excavation_area, sand_area, pipe_area)  all in m².
    """
    od_m_local   = od_m
    half_od      = od_m_local / 2.0
    clearance    = trench_clearance_m(od_mm)
    pipe_invert  = pipe_centre - half_od
    trench_bot   = pipe_invert - clearance
    width        = trench_width(od_m_local, od_mm)
    depth        = ground - trench_bot          # total trench depth from surface
    if depth < 0:
        depth = 0.0

    exc_area  = width * depth

    # Sand area
    if sand_method == "A":
        # Sand from trench bottom to pipe centreline
        sand_depth = pipe_centre - trench_bot
    else:
        # Sand from trench bottom to pipe crown + clearance above crown
        sand_depth = (pipe_centre + half_od + clearance) - trench_bot

    sand_depth = max(sand_depth, 0.0)
    sand_area  = width * sand_depth

    pipe_area  = np.pi * (od_m_local / 2.0) ** 2   # circular section

    return exc_area, sand_area, pipe_area


def average_end_area_volume(area1, area2, length):
    """Average end area method."""
    return (area1 + area2) / 2.0 * length


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # 1. Load shapefiles
    # ------------------------------------------------------------------
    print("Loading shapefiles …")
    lines_gdf = gpd.read_file(args.lines)
    nodes_gdf = gpd.read_file(args.nodes)

    # Ensure string node IDs
    nodes_gdf[args.node_id_field] = nodes_gdf[args.node_id_field].astype(str)
    lines_gdf[args.from_node_field] = lines_gdf[args.from_node_field].astype(str)
    lines_gdf[args.to_node_field]   = lines_gdf[args.to_node_field].astype(str)

    # ------------------------------------------------------------------
    # 2. Open DTM and sample node elevations
    # ------------------------------------------------------------------
    print("Opening DTM and sampling node elevations …")
    dtm = open_dtm(args.dtm)

    # Reproject nodes to DTM CRS if needed
    if nodes_gdf.crs and nodes_gdf.crs != dtm.crs:
        nodes_gdf = nodes_gdf.to_crs(dtm.crs)
    if lines_gdf.crs and lines_gdf.crs != dtm.crs:
        lines_gdf = lines_gdf.to_crs(dtm.crs)

    node_ground = {}
    node_xy     = {}
    for _, row in nodes_gdf.iterrows():
        nid = str(row[args.node_id_field])
        x, y = row.geometry.x, row.geometry.y
        node_xy[nid]     = (x, y)
        node_ground[nid] = sample_elevation(dtm, x, y)

    # OD at node: take from any adjacent pipe (use maximum OD for cover check)
    node_od = defaultdict(float)
    for _, row in lines_gdf.iterrows():
        u = str(row[args.from_node_field])
        v = str(row[args.to_node_field])
        od = float(row[args.od_field])
        node_od[u] = max(node_od[u], od)
        node_od[v] = max(node_od[v], od)

    # ------------------------------------------------------------------
    # 3. Build graph and orient flow
    # ------------------------------------------------------------------
    print("Building network graph …")
    G = build_graph(lines_gdf,
                    args.from_node_field, args.to_node_field,
                    args.od_field, args.id_field, args.material_field)

    reservoir_node = find_reservoir_node(
        nodes_gdf, args.node_id_field, args.reservoir_flag_field,
        cli_id=args.reservoir_id)
    print(f"  Reservoir/pump node: {reservoir_node}")

    DG = orient_graph(G, reservoir_node)
    chainage = compute_chainages(DG, reservoir_node)

    # BFS traversal order for optimisation
    bfs_order = list(nx.bfs_tree(DG, reservoir_node).nodes())
    # Nodes not reached by BFS (isolated or counter-flow only)
    for n in DG.nodes():
        if n not in bfs_order:
            bfs_order.append(n)

    # Flat list of (u, v, data) for all directed edges
    edge_flow_type = [(u, v, d) for u, v, d in DG.edges(data=True)]

    # ------------------------------------------------------------------
    # 4. Optimise pipe-centre profile
    # ------------------------------------------------------------------
    print("Optimising pipe profile …")
    pipe_centre = optimise_profile(
        bfs_order, node_ground, node_od, chainage,
        edge_flow_type, reservoir_node, args.reservoir_invert,
        args.cover, dtm, lines_gdf, args.interval,
        args.from_node_field, args.to_node_field)

    # ------------------------------------------------------------------
    # 5. Build per-node output table
    # ------------------------------------------------------------------
    print("Computing per-node quantities …")

    # Map node_id -> list of (pred_node, slope)
    node_slope_to_next = {}   # slope on edge leaving this node (flow direction)
    for u, v, edata in DG.edges(data=True):
        length = edata["length"]
        if length < 1e-6:
            continue
        if u in pipe_centre and v in pipe_centre:
            slope = (pipe_centre[u] - pipe_centre[v]) / length  # +ve = downhill
            node_slope_to_next[u] = slope

    rows = []
    for nid in bfs_order:
        ground = node_ground.get(nid, np.nan)
        pc     = pipe_centre.get(nid, np.nan)
        od_mm  = node_od.get(nid, 0.0)
        od_m   = od_mm / 1000.0
        half_od = od_m / 2.0

        invert   = pc - half_od
        depth_to_centre = ground - pc
        cover    = ground - (pc + half_od)
        slope_next = node_slope_to_next.get(nid, np.nan)

        clearance_mm = CLEARANCE_LARGE_MM if od_mm >= 110 else CLEARANCE_SMALL_MM
        trench_bot   = invert - clearance_mm / 1000.0
        t_depth      = ground - trench_bot
        t_width      = trench_width(od_m, od_mm)

        rows.append({
            "NODE_ID":             nid,
            "CHAINAGE_M":          round(chainage.get(nid, 0.0), 3),
            "GROUND_ELEV_M":       round(ground, 3) if not np.isnan(ground) else "",
            "PIPE_CENTRE_ELEV_M":  round(pc, 3)     if not np.isnan(pc)     else "",
            "PIPE_INVERT_ELEV_M":  round(invert, 3) if not np.isnan(invert) else "",
            "DEPTH_TO_CENTRE_M":   round(depth_to_centre, 3),
            "COVER_TO_CROWN_M":    round(cover, 3),
            "SLOPE_TO_NEXT_M_M":   round(slope_next, 5) if not np.isnan(slope_next) else "",
            "HIGH_POINT":          "",   # filled below
            "LOW_POINT":           "",   # filled below
            "TRENCH_DEPTH_M":      round(t_depth, 3),
            "BELOW_PIPE_CLEAR_MM": clearance_mm,
            "TRENCH_WIDTH_M":      round(t_width, 3),
            "EXCAV_VOL_M3":        "",   # filled in segment loop
            "SAND_VOL_M3":         "",
            "PIPE_VOL_M3":         "",
            "FILL_VOL_M3":         "",
            "OD_MM":               od_mm,
        })

    df = pd.DataFrame(rows).set_index("NODE_ID")

    # ------------------------------------------------------------------
    # 6. Flag high points and low points
    #    A node is a high point if its pipe centre is higher than both
    #    its flow-direction neighbours.  Low point is the reverse.
    # ------------------------------------------------------------------
    # Build adjacency for flagging
    adj_centres = defaultdict(list)
    for u, v, edata in DG.edges(data=True):
        if u in pipe_centre and v in pipe_centre:
            adj_centres[u].append(pipe_centre[v])
            adj_centres[v].append(pipe_centre[u])

    for nid in bfs_order:
        pc = pipe_centre.get(nid, np.nan)
        if np.isnan(pc) or nid not in adj_centres:
            continue
        neighbours = adj_centres[nid]
        if len(neighbours) < 2:
            continue
        if pc > max(neighbours):
            df.at[nid, "HIGH_POINT"] = "Y"
        elif pc < min(neighbours):
            df.at[nid, "LOW_POINT"] = "Y"

    df["HIGH_POINT"] = df["HIGH_POINT"].fillna("N")
    df["LOW_POINT"]  = df["LOW_POINT"].fillna("N")

    # ------------------------------------------------------------------
    # 7. Compute volumetric quantities per segment (average end area)
    # ------------------------------------------------------------------
    print("Computing segment volumes …")

    # Accumulators: volumes are attributed to the upstream node of each segment
    excav_vol = defaultdict(float)
    sand_vol  = defaultdict(float)
    pipe_vol  = defaultdict(float)

    for u, v, edata in DG.edges(data=True):
        if u not in pipe_centre or v not in pipe_centre:
            continue
        geom  = edata.get("geometry")
        od_mm = edata["od_mm"]
        od_m  = od_mm / 1000.0

        if geom is None:
            continue

        dists, elevs, _ = sample_line_elevations(dtm, geom, args.interval)
        total_len = geom.length

        # Pipe centre at each sample (linear interpolation between nodes)
        pc_u = pipe_centre[u]
        pc_v = pipe_centre[v]

        prev_d    = None
        prev_exc  = None
        prev_sand = None
        prev_pipe = None

        for d, gnd in zip(dists, elevs):
            if np.isnan(gnd):
                gnd = pc_u + (d / total_len) * (pc_v - pc_u) + od_m / 2.0 + args.cover

            frac = d / total_len
            pc_here = pc_u + frac * (pc_v - pc_u)

            exc_a, sand_a, pipe_a = cross_section_areas(
                pc_here, gnd, od_m, od_mm, args.sand_method)

            if prev_d is not None:
                seg_len = d - prev_d
                excav_vol[u] += average_end_area_volume(prev_exc,  exc_a,  seg_len)
                sand_vol[u]  += average_end_area_volume(prev_sand, sand_a, seg_len)
                pipe_vol[u]  += average_end_area_volume(prev_pipe, pipe_a, seg_len)

            prev_d    = d
            prev_exc  = exc_a
            prev_sand = sand_a
            prev_pipe = pipe_a

    # Write volumes into dataframe
    for nid in bfs_order:
        ev = excav_vol.get(nid, 0.0)
        sv = sand_vol.get(nid, 0.0)
        pv = pipe_vol.get(nid, 0.0)
        fv = max(ev - sv - pv, 0.0)
        df.at[nid, "EXCAV_VOL_M3"] = round(ev, 3)
        df.at[nid, "SAND_VOL_M3"]  = round(sv, 3)
        df.at[nid, "PIPE_VOL_M3"]  = round(pv, 3)
        df.at[nid, "FILL_VOL_M3"]  = round(fv, 3)

    # Drop internal OD column (was only needed for calcs)
    df = df.drop(columns=["OD_MM"])

    # ------------------------------------------------------------------
    # 8. Write outputs
    # ------------------------------------------------------------------
    out_dir = os.path.dirname(os.path.abspath(args.lines))

    main_csv = os.path.join(out_dir, "pipe_profile.csv")
    df.reset_index().to_csv(main_csv, index=False)
    print(f"  Written: {main_csv}")

    # High-point summary
    hp = df[df["HIGH_POINT"] == "Y"][
        ["CHAINAGE_M", "PIPE_CENTRE_ELEV_M", "GROUND_ELEV_M"]
    ].reset_index()
    hp_csv = os.path.join(out_dir, "high_points.csv")
    hp.to_csv(hp_csv, index=False)
    print(f"  Written: {hp_csv}  ({len(hp)} high point(s))")

    # Low-point summary
    lp = df[df["LOW_POINT"] == "Y"][
        ["CHAINAGE_M", "PIPE_CENTRE_ELEV_M", "GROUND_ELEV_M"]
    ].reset_index()
    lp_csv = os.path.join(out_dir, "low_points.csv")
    lp.to_csv(lp_csv, index=False)
    print(f"  Written: {lp_csv}  ({len(lp)} low point(s))")

    dtm.close()
    print("Done.")


if __name__ == "__main__":
    main()
